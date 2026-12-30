// The same scale on both axes makes the displayed distances comparable.
const map = document.querySelector('#map')
const slider = document.querySelector('#position')
const books = document.querySelector('#filtered')
const points = [
  [0, 5],
  [0, 9],
  [1, 1],
  [1, 7],
  [2, 4],
  [2, 10],
  [3, 6],
  [3, 2],
  [4, 9],
  [4, 12],
  [5, 4],
  [5, 7],
  [6, 1],
  [6, 11],
  [7, 4],
  [7, 8],
  [8, 2],
  [8, 6],
  [8, 10],
  [9, 0],
  [9, 8],
  [10, 4],
  [10, 11],
  [11, 1],
  [11, 7],
  [12, 3],
  [12, 9],
  [13, 6],
  [13, 12],
  [14, 1],
  [14, 4],
  [14, 10],
  [15, 7],
  [15, 3],
  [16, 5],
  [16, 11],
  [17, 0],
  [17, 8],
  [18, 2],
  [18, 6],
  [18, 10],
  [19, 4],
  [19, 12],
  [20, 1],
  [20, 8],
  [21, 5],
  [21, 10],
  [22, 3],
  [22, 7],
].map(([x, y], i) => ({ x, y, id: i + 1, book: i % 3 === 0 || i % 7 === 0 }))
const px = (x) => 42 + 18 * x
const py = (y) => 243 - 18 * y

function draw() {
  const x = slider.valueAsNumber
  const distance = (p) => (p.x - x) ** 2 + (p.y - 6) ** 2
  const eligible = (p) => !books.checked || p.book
  const top = points
    .filter(eligible)
    .sort((a, b) => distance(a) - distance(b) || a.id - b.id)
    .slice(0, 3)
  const radius = 18 * Math.sqrt(distance(top[2]))
  map.querySelector('#area').innerHTML =
    '<circle r="138" fill="url(#halo)"/>' +
    '<circle r="' +
    radius +
    '" fill="#80ffca09" stroke="#7eeaba88" stroke-dasharray="3 5"/>'
  for (const id of ['query', 'area']) {
    map.querySelector('#' + id).setAttribute('transform', 'translate(' + px(x) + ' 135)')
  }
  map.querySelector('#links').innerHTML = top
    .map(
      (p) =>
        '<line x1="' +
        px(x) +
        '" y1="135" x2="' +
        px(p.x) +
        '" y2="' +
        py(p.y) +
        '" stroke="#abf7cd" stroke-width="1.7"/>',
    )
    .join('')
  map.querySelector('#points').innerHTML = points
    .map((p) => {
      const hit = top.includes(p)
      const label = hit
        ? '<text x="0" y="' +
          (p.y > 6 ? -13 : 22) +
          '" text-anchor="middle" fill="#daffeb" font-size="13" font-family="monospace">#' +
          p.id +
          '</text>'
        : ''
      return (
        '<g transform="translate(' +
        px(p.x) +
        ' ' +
        py(p.y) +
        ')" opacity="' +
        (eligible(p) ? 1 : 0.14) +
        '">' +
        '<circle r="' +
        (hit ? 7 : 4) +
        '" fill="' +
        (hit ? '#8efec1' : p.book ? '#6dab96' : '#47796b') +
        '"/>' +
        label +
        '</g>'
      )
    })
    .join('')
  slider.setAttribute('aria-valuetext', 'Query at ' + x + ', 6')
  document.querySelector('#results').innerHTML = top
    .map((p) => '<span><b>#' + p.id + '</b> · ' + distance(p) + '</span>')
    .join('')
}
function move(event) {
  const box = map.getBoundingClientRect()
  slider.value = (((event.clientX - box.left) * 480) / box.width - 42) / 18
  draw()
}
map.addEventListener('pointerdown', (e) => {
  map.setPointerCapture(e.pointerId)
  move(e)
})
map.addEventListener('pointermove', (e) => {
  if (map.hasPointerCapture(e.pointerId)) move(e)
})
slider.addEventListener('input', draw)
books.addEventListener('change', draw)
draw()
