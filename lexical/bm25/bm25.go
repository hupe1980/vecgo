package bm25

import (
	"cmp"
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/hupe1980/vecgo/lexical"
	"github.com/hupe1980/vecgo/model"
)

const (
	k1 = 1.2
	b  = 0.75
)

type posting struct {
	docID uint32
	count uint32
}

// Keep ordinary scratch reusable without retaining a large one-off query.
const maxScratch = 1024

type termIterator struct {
	term     string
	postings []posting
	weight   float64
}

type termIterators struct {
	iters     []termIterator
	positions map[string]int
}

// MemoryIndex scores BM25 one document at a time under a shared read lock.
type MemoryIndex struct {
	mu           sync.RWMutex
	pkToDocID    map[model.ID]uint32
	docIDToPK    []model.ID
	freeIDs      []uint32
	docLengths   []uint32
	inverted     map[string][]posting
	docTerms     [][]string
	totalLength  uint64
	docCount     int
	frequencies  map[string]uint32
	iteratorPool sync.Pool
	heapPool     sync.Pool
}

// New creates an empty BM25 index.
func New() *MemoryIndex {
	return &MemoryIndex{
		pkToDocID:   make(map[model.ID]uint32),
		inverted:    make(map[string][]posting),
		frequencies: make(map[string]uint32),
		iteratorPool: sync.Pool{New: func() any {
			return &termIterators{iters: make([]termIterator, 0, 8), positions: make(map[string]int)}
		}},
		heapPool: sync.Pool{New: func() any {
			h := make(candidateHeap, 0, 64)
			return &h
		}},
	}
}

var _ lexical.FilteredIndex = (*MemoryIndex)(nil)

// Add replaces the text for id. A tokenless document leaves the corpus.
func (idx *MemoryIndex) Add(id model.ID, text string) error {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	tf := idx.frequencies
	defer func() {
		if len(tf) > maxScratch {
			idx.frequencies = make(map[string]uint32)
		} else {
			clear(tf)
		}
	}()
	var length uint32
	for token := range strings.FieldsSeq(text) {
		if length == math.MaxUint32 {
			return errors.New("bm25: document too long")
		}
		length++
		tf[strings.ToLower(token)]++
	}
	idx.deleteLocked(id)
	if length == 0 {
		return nil
	}
	var docID uint32
	if len(idx.freeIDs) > 0 {
		docID = idx.freeIDs[len(idx.freeIDs)-1]
		idx.freeIDs = idx.freeIDs[:len(idx.freeIDs)-1]
		idx.pkToDocID[id] = docID
		idx.docIDToPK[docID] = id
	} else {
		if uint64(len(idx.docIDToPK)) >= math.MaxUint32 {
			return errors.New("bm25: document limit reached")
		}
		docID = uint32(len(idx.docIDToPK))
		idx.pkToDocID[id] = docID
		idx.docIDToPK = append(idx.docIDToPK, id)
		idx.docLengths = append(idx.docLengths, 0)
		idx.docTerms = append(idx.docTerms, nil)
	}

	idx.docLengths[docID] = length
	idx.totalLength += uint64(length)
	idx.docCount++
	// Store terms for efficient delete
	terms := make([]string, 0, len(tf))
	for token, count := range tf {
		// FieldsSeq returns substrings. A posting must not pin the original text.
		t := strings.Clone(token)
		terms = append(terms, t)
		list := idx.inverted[t]
		pos := len(list)
		if pos > 0 && list[pos-1].docID > docID {
			pos, _ = slices.BinarySearchFunc(list, docID, compareDoc)
		}
		idx.inverted[t] = slices.Insert(list, pos, posting{docID: docID, count: count})
	}
	idx.docTerms[docID] = terms

	return nil
}

func (idx *MemoryIndex) Delete(id model.ID) error {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.deleteLocked(id)
	return nil
}

func (idx *MemoryIndex) deleteLocked(id model.ID) {
	docID, ok := idx.pkToDocID[id]
	if !ok {
		return
	}

	length := idx.docLengths[docID]
	terms := idx.docTerms[docID]

	// Remove from inverted index - only scan terms this doc has
	for _, t := range terms {
		postings := idx.inverted[t]
		if i, found := slices.BinarySearchFunc(postings, docID, compareDoc); found {
			idx.inverted[t] = slices.Delete(postings, i, i+1)
		}
		if len(idx.inverted[t]) == 0 {
			delete(idx.inverted, t)
		}
	}

	// Update stats
	idx.totalLength -= uint64(length)
	idx.docCount--

	// Clear dense data
	idx.docLengths[docID] = 0
	idx.docIDToPK[docID] = 0
	idx.docTerms[docID] = nil

	// Remove mapping
	delete(idx.pkToDocID, id)

	// Add to free list
	idx.freeIDs = append(idx.freeIDs, docID)
}

// Search returns up to k hits by descending BM25 score, then ascending ID.
func (idx *MemoryIndex) Search(ctx context.Context, text string, k int) ([]model.Candidate, error) {
	return idx.SearchFiltered(ctx, text, k, nil)
}

func compareDoc(p posting, id uint32) int { return cmp.Compare(p.docID, id) }

// SearchFiltered returns the best k accepted matches. It calls accept only for
// competitive candidates, under a read lock. The callback must not re-enter the index.
func (idx *MemoryIndex) SearchFiltered(ctx context.Context, text string, k int, accept func(model.ID) (bool, error)) ([]model.Candidate, error) {
	if k <= 0 {
		return nil, errors.New("bm25: k must be positive")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if idx.docCount == 0 {
		return nil, nil
	}

	// Repeated terms increase weight without revisiting the same posting list.
	wrap := idx.iteratorPool.Get().(*termIterators)
	iters := wrap.iters[:0]
	defer func() {
		if cap(iters) <= maxScratch {
			clear(iters)
			clear(wrap.positions)
			wrap.iters = iters[:0]
			idx.iteratorPool.Put(wrap)
		}
	}()
	tokens := 0
	for raw := range strings.FieldsSeq(text) {
		tokens++
		if tokens&255 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		term := strings.ToLower(raw)
		if i, ok := wrap.positions[term]; ok {
			iters[i].weight++
			continue
		}
		if list := idx.inverted[term]; len(list) > 0 {
			wrap.positions[term] = len(iters)
			iters = append(iters, termIterator{term: term, postings: list, weight: 1})
		}
	}
	if err := ctx.Err(); err != nil || len(iters) == 0 {
		return nil, err
	}
	// Fix accumulation order even when the caller permutes the terms.
	slices.SortFunc(iters, func(a, b termIterator) int { return cmp.Compare(a.term, b.term) })
	for i := range iters {
		iters[i].weight *= idx.computeIDF(len(iters[i].postings))
	}
	norm := k1 * b * float64(idx.docCount) / float64(idx.totalLength)
	h := idx.heapPool.Get().(*candidateHeap)
	*h = (*h)[:0]
	defer func() {
		if cap(*h) <= maxScratch {
			idx.heapPool.Put(h)
		}
	}()

	for step := 0; ; step++ {
		if step&255 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		minDoc := uint32(math.MaxUint32)
		for i := range iters {
			if list := iters[i].postings; len(list) > 0 {
				minDoc = min(minDoc, list[0].docID)
			}
		}
		if minDoc == math.MaxUint32 {
			break
		}
		base := k1*(1-b) + norm*float64(idx.docLengths[minDoc])
		var score, correction float64
		for i := range iters {
			it := &iters[i]
			if len(it.postings) == 0 || it.postings[0].docID != minDoc {
				continue
			}
			tf := float64(it.postings[0].count)
			it.postings = it.postings[1:]
			term := it.weight * (tf * (k1 + 1) / (tf + base))
			// Compensate rounding when equally weighted terms exchange frequencies.
			sum := score + term
			if score >= term {
				correction += (score - sum) + term
			} else {
				correction += (term - sum) + score
			}
			score = sum
		}
		score += correction

		pk := idx.docIDToPK[minDoc]
		candidate := textHit{ID: pk, Score: score}
		// Only eligible hits enter the heap. Once full, its worst hit is a
		// bound even when a later match has the same score and a smaller ID.
		if len(*h) == k && !worse((*h)[0], candidate) {
			continue
		}
		if accept != nil {
			ok, err := accept(pk)
			if err != nil {
				return nil, err
			}
			if !ok {
				continue
			}
		}
		if len(*h) < k {
			h.push(candidate)
		} else {
			(*h)[0] = candidate
			h.down(0, len(*h))
		}
	}

	// Pop worst first into the result in reverse order.
	candidates := make([]model.Candidate, len(*h))
	for i := len(*h) - 1; i >= 0; i-- {
		hit := h.pop()
		candidates[i] = model.Candidate{ID: hit.ID, Score: float32(hit.Score)}
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return candidates, nil
}

func (idx *MemoryIndex) computeIDF(df int) float64 {
	N := float64(idx.docCount)
	n := float64(df)
	return math.Log(1 + (N-n+0.5)/(n+0.5))
}

func (idx *MemoryIndex) Close() error {
	return nil
}

// Keep the full BM25 precision until heap admission and ordering finish.
type textHit struct {
	ID    model.ID
	Score float64
}

// candidateHeap is a min-heap of candidates by score.
type candidateHeap []textHit

func worse(a, b textHit) bool {
	return a.Score < b.Score || (a.Score == b.Score && a.ID > b.ID)
}

func (h *candidateHeap) push(x textHit) {
	*h = append(*h, x)
	h.up(len(*h) - 1)
}

func (h *candidateHeap) pop() textHit {
	old := *h
	n := len(old)
	root := old[0]
	(*h)[0] = old[n-1]
	*h = old[0 : n-1]
	if len(*h) > 0 {
		h.down(0, len(*h))
	}
	return root
}

func (h *candidateHeap) up(j int) {
	for {
		i := (j - 1) / 2
		if i == j || !worse((*h)[j], (*h)[i]) {
			break
		}
		(*h)[j], (*h)[i] = (*h)[i], (*h)[j]
		j = i
	}
}

func (h *candidateHeap) down(i0, n int) {
	i := i0
	for {
		j1 := 2*i + 1
		if j1 >= n || j1 < 0 {
			break
		}
		j := j1
		if j2 := j1 + 1; j2 < n && worse((*h)[j2], (*h)[j1]) {
			j = j2
		}
		if !worse((*h)[j], (*h)[i]) {
			break
		}
		(*h)[i], (*h)[j] = (*h)[j], (*h)[i]
		i = j
	}
}
