const menu = document.querySelector('.sidebar details')
if (menu) {
  const narrow = matchMedia('(max-width:895px)')
  const update = () => {
    menu.open = !narrow.matches
  }
  narrow.addEventListener('change', update)
  update()
}

const icon =
  '<svg aria-hidden="true" viewBox="0 0 20 20"><rect x="7" y="7" width="10" height="11" rx="2"/><path d="M4 13H3V3h9v1"/></svg>'
for (const block of document.querySelectorAll('pre, .install')) {
  if (block.tagName === 'PRE') block.tabIndex = 0
  const code = block.querySelector('code')
  if (!code || !navigator.clipboard) continue
  const copy = document.createElement('button')
  copy.className = 'copy'
  copy.innerHTML = icon
  copy.setAttribute('aria-label', 'Copy code')
  copy.setAttribute('aria-live', 'polite')
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trimEnd())
      copy.textContent = 'Copied'
    } catch {
      const range = document.createRange()
      range.selectNodeContents(code)
      document.getSelection().removeAllRanges()
      document.getSelection().addRange(range)
      copy.textContent = 'Selected'
    }
    setTimeout(() => {
      copy.innerHTML = icon
    }, 1600)
  })
  if (block.tagName === 'PRE') {
    const wrap = document.createElement('div')
    wrap.className = 'code'
    block.before(wrap)
    const label = document.createElement('small')
    label.textContent = code.dataset.lang === 'shellscript' ? 'Shell' : code.dataset.lang || 'Go'
    wrap.append(label, copy, block)
  } else block.append(copy)
}

const dialog = document.querySelector('#search')
const field = dialog.querySelector('input')
const results = dialog.querySelector('nav')
const statusText = dialog.querySelector('p')
const trigger = document.querySelector('[data-search]')
let index
function showResults() {
  if (!index) return
  const query = field.value.toLowerCase().replace(/\b(?:vecgo|db)\./g, '')
  const terms = query.match(/[\p{L}\p{N}_]+/gu) || []
  const matches = index
    .map((page) => {
      const title = page.title.toLowerCase()
      const body = page.text
      let score = 0
      for (const word of terms) {
        if (!body.includes(word)) return null
        // Prefer guides dedicated to a term over passing mentions.
        score += Math.min(5, body.split(word, 6).length - 1)
        if (title.includes(word)) score += 6
        if (page.description.toLowerCase().includes(word)) score += 2
      }
      return { page, score }
    })
    .filter(Boolean)
    .sort((a, b) => b.score - a.score)
  results.replaceChildren()
  statusText.textContent = matches.length
    ? matches.length === 1
      ? '1 page'
      : matches.length + ' pages'
    : 'No matches. Try “commit”, “filter” or “WithExact”.'
  for (const { page } of matches) {
    const link = document.createElement('a')
    link.href = page.url
    if (link.href === location.href) {
      link.addEventListener('click', (event) => {
        event.preventDefault()
        dialog.close()
        document.getElementById('content').scrollIntoView()
      })
    }
    link.textContent = page.title
    const excerpt = document.createElement('small')
    excerpt.textContent = page.description
    link.append(excerpt)
    results.append(link)
  }
}
async function searchDocs() {
  dialog.showModal()
  field.select()
  if (!index) {
    statusText.textContent = 'Loading documentation…'
    try {
      const response = await fetch(dialog.dataset.index)
      if (!response.ok) throw Error()
      index = (await response.json())
        .filter((page) => page.body)
        .map((page) => ({
          ...page,
          text: [page.title, page.description, page.body].join(' ').toLowerCase(),
        }))
    } catch {
      statusText.textContent =
        'Could not load search. Close this window and use the documentation menu.'
      return
    }
  }
  showResults()
}
dialog.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    e.preventDefault()
    dialog.close()
  }
})
trigger.hidden = false
trigger.addEventListener('click', searchDocs)
field.addEventListener('input', showResults)
field.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === 'ArrowDown') {
    e.preventDefault()
    if (e.key === 'Enter') results.firstElementChild?.click()
    else results.firstElementChild?.focus()
  }
})
results.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault()
    const next =
      e.key === 'ArrowDown' ? e.target.nextElementSibling : e.target.previousElementSibling
    const target = next || field
    target.focus()
  }
})
document.addEventListener('keydown', (e) => {
  if (dialog.open || e.altKey || e.target.matches('input,textarea,[contenteditable]')) return
  if (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
    e.preventDefault()
    searchDocs()
  }
})
