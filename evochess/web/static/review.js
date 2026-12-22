import {
  Chessboard,
  FEN,
} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/src/Chessboard.js";
import {
  Markers,
  MARKER_TYPE,
} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/src/extensions/markers/Markers.js";

const ASSETS_URL = "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/assets/";
const PLACEHOLDER = "Escolha uma partida…";

const elements = {
  board: document.getElementById("board"),
  saved: document.getElementById("saved"),
  savedTitle: document.getElementById("saved-title"),
  savedMeta: document.getElementById("saved-meta"),
  savedList: document.getElementById("saved-list"),
  openFile: document.getElementById("open-file"),
  openOther: document.getElementById("open-other"),
  file: document.getElementById("file"),
  empty: document.getElementById("empty"),
  noMatches: document.getElementById("no-matches"),
  error: document.getElementById("error"),
  errorTitle: document.getElementById("error-title"),
  errorMessage: document.getElementById("error-message"),
  game: document.getElementById("game"),
  white: document.getElementById("white"),
  black: document.getElementById("black"),
  result: document.getElementById("result"),
  moveCount: document.getElementById("move-count"),
  moves: document.getElementById("moves"),
  moveRows: document.getElementById("move-rows"),
  first: document.getElementById("first"),
  prev: document.getElementById("prev"),
  next: document.getElementById("next"),
  last: document.getElementById("last"),
  nowMove: document.getElementById("now-move"),
  nowPly: document.getElementById("now-ply"),
};

const board = new Chessboard(elements.board, {
  position: FEN.start,
  assetsUrl: ASSETS_URL,
  style: { pieces: { file: "pieces/standard.svg" } },
  extensions: [{ class: Markers, props: { autoMarkers: null } }],
});

// Partida aberta (como a API devolve) e o meio-lance mostrado; 0 é a posição inicial.
let match = null;
let ply = 0;
// Botão de cada meio-lance na tabela, pelo índice do meio-lance (1 em diante).
let moveButtons = [];
let hasSavedMatches = false;
// Partidas salvas (resumos da API), a escolhida na lista e a destacada pelo teclado.
let summaries = [];
let chosenName = null;
let activeIndex = -1;

// Texto

function resultText(result) {
  return result === "1/2-1/2" ? "½-½" : result;
}

function movesText(count) {
  return count === 1 ? "1 lance" : `${count} lances`;
}

// Número do lance e cor de cada meio-lance, a partir do FEN inicial (vez e nº do lance).
function plyNumbering(index) {
  const [, turn, , , , fullmove] = match.start.split(" ");
  const step = index - 1 + (turn === "w" ? 0 : 1);
  return { number: Number(fullmove) + Math.floor(step / 2), white: step % 2 === 0 };
}

// "23. a4" para as brancas e "23... Nc6" para as pretas.
function plyLabel(index) {
  const { number, white } = plyNumbering(index);
  return `${number}.${white ? "" : ".."} ${match.plies[index - 1].san}`;
}

// Segunda linha de cada partida salva: "jogadores · resultado · N lances".
function summaryMeta(summary) {
  if (!summary.readable) return "não deu para ler";
  return `${summary.white} × ${summary.black} · ${resultText(summary.result)} · ${movesText(summary.moves)}`;
}

// Estados do painel

function showPanel(state) {
  elements.empty.hidden = state !== "empty";
  elements.noMatches.hidden = state !== "no-matches";
  elements.error.hidden = state !== "error";
  elements.game.hidden = state !== "game";
  elements.board.classList.toggle("dim", state !== "game");
}

function showNoGame() {
  match = null;
  board.removeMarkers();
  board.setPosition(FEN.start, false);
  showPanel(hasSavedMatches ? "empty" : "no-matches");
}

function showError(fileName, message) {
  showNoGame();
  elements.errorTitle.textContent = `Não deu para ler ${fileName}.`;
  elements.errorMessage.textContent = message;
  showPanel("error");
}

// Partida

function buildMoveTable() {
  moveButtons = [];
  const rows = [];
  let row = null;
  match.plies.forEach((item, position) => {
    const index = position + 1;
    const { number, white } = plyNumbering(index);
    if (white || row === null) {
      row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.className = "n";
      cell.textContent = `${number}.`;
      // A última célula só preenche o resto da linha, com as colunas dos lances juntas à esquerda.
      const rest = document.createElement("td");
      rest.className = "rest";
      row.append(cell, document.createElement("td"), document.createElement("td"), rest);
      rows.push(row);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = item.san;
    button.addEventListener("click", () => goTo(index));
    row.children[white ? 1 : 2].append(button);
    moveButtons[index] = button;
  });
  const end = document.createElement("tr");
  end.className = "end";
  const cell = document.createElement("td");
  cell.colSpan = 4;
  cell.textContent = [resultText(match.headers.Result), match.ending].filter(Boolean).join(" · ");
  end.append(cell);
  rows.push(end);
  elements.moveRows.replaceChildren(...rows);
}

function showMatch(data) {
  match = data;
  ply = 0;
  const { headers } = match;
  elements.white.textContent = headers.White;
  elements.black.textContent = headers.Black;
  const result = resultText(headers.Result);
  // "1-0 por xeque-mate"; partida sem resultado ou término de fora: "* · cortada no limite...".
  const ending = match.ending ?? headers.Termination;
  if (!ending) elements.result.textContent = result;
  else if (headers.Result === "*" || !match.ending) elements.result.textContent = `${result} · ${ending}`;
  else elements.result.textContent = `${result} por ${ending}`;
  elements.moveCount.textContent = movesText(match.moves);
  buildMoveTable();
  showPanel("game");
  elements.moves.scrollTop = 0;
  goTo(0);
}

// Rola só a tabela de lances, para o lance atual ficar no meio dela.
function centerCurrentMove() {
  const button = moveButtons[ply];
  if (!button) {
    elements.moves.scrollTop = 0;
    return;
  }
  const box = elements.moves.getBoundingClientRect();
  const item = button.getBoundingClientRect();
  elements.moves.scrollTop += item.top - box.top - (elements.moves.clientHeight - item.height) / 2;
}

function goTo(index) {
  if (match === null) return;
  ply = Math.max(0, Math.min(match.plies.length, index));
  const current = ply === 0 ? null : match.plies[ply - 1];
  board.removeMarkers(MARKER_TYPE.square);
  if (current) {
    board.addMarker(MARKER_TYPE.square, current.from);
    board.addMarker(MARKER_TYPE.square, current.to);
  }
  board.setPosition(current ? current.fen : match.start, true);

  moveButtons.forEach((button, position) => {
    if (position === ply) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  });
  const total = match.plies.length;
  elements.first.disabled = ply === 0;
  elements.prev.disabled = ply === 0;
  elements.next.disabled = ply === total;
  elements.last.disabled = ply === total;
  elements.nowMove.textContent = ply === 0 ? "Posição inicial" : plyLabel(ply);
  elements.nowPly.textContent = `· meio-lance ${ply} de ${total}`;
  centerCurrentMove();
}

// Origem da partida

async function openFromResponse(request, fileName) {
  let response;
  try {
    response = await request;
  } catch {
    showError(fileName, "O servidor não respondeu. Confira se o evochess-play está rodando.");
    return false;
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    showError(fileName, data?.detail ?? `Erro ${response.status} no servidor.`);
    return false;
  }
  showMatch(data);
  return true;
}

// Lista de partidas salvas

// Texto do gatilho: título e, se houver, a linha de baixo; sem título fica o texto de espera.
function setTrigger(title, meta = "", placeholder = false) {
  elements.savedTitle.textContent = title;
  elements.savedTitle.classList.toggle("placeholder", placeholder);
  elements.savedMeta.textContent = meta;
  elements.savedMeta.hidden = !meta;
  elements.saved.title = meta ? `${title} · ${meta}` : "";
}

function showChosen() {
  const summary = summaries.find((item) => item.name === chosenName);
  if (summary) setTrigger(summary.name, summaryMeta(summary));
  else setTrigger(PLACEHOLDER, "", true);
}

function optionId(index) {
  return `saved-option-${index}`;
}

function buildList() {
  const items = summaries.map((summary, index) => {
    const item = document.createElement("li");
    item.id = optionId(index);
    item.className = "picker-option";
    item.setAttribute("role", "option");
    item.title = `${summary.name} · ${summaryMeta(summary)}`;
    const text = document.createElement("span");
    text.className = "picker-text";
    const title = document.createElement("span");
    title.className = "picker-title";
    title.textContent = summary.name;
    const meta = document.createElement("span");
    meta.className = "picker-meta";
    meta.textContent = summaryMeta(summary);
    text.append(title, meta);
    const check = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    check.setAttribute("class", "picker-check");
    check.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-check");
    check.append(use);
    item.append(text, check);
    item.addEventListener("click", () => choose(index));
    item.addEventListener("mousemove", () => setActive(index, false));
    return item;
  });
  elements.savedList.replaceChildren(...items);
}

function isOpen() {
  return !elements.savedList.hidden;
}

function setActive(index, scroll = true) {
  activeIndex = index;
  [...elements.savedList.children].forEach((item, position) => {
    item.classList.toggle("active", position === index);
  });
  if (index < 0) {
    elements.saved.removeAttribute("aria-activedescendant");
    return;
  }
  elements.saved.setAttribute("aria-activedescendant", optionId(index));
  if (scroll) elements.savedList.children[index].scrollIntoView({ block: "nearest" });
}

// A lista é fixa na janela, para nenhum ancestral cortá-la; abre para cima se faltar espaço.
function placeList() {
  const box = elements.saved.getBoundingClientRect();
  const gap = 4;
  const margin = 8;
  const below = window.innerHeight - box.bottom - gap - margin;
  const above = box.top - gap - margin;
  const upward = below < 160 && above > below;
  const list = elements.savedList.style;
  list.left = `${box.left}px`;
  list.width = `${box.width}px`;
  list.maxHeight = `${Math.min(320, upward ? above : below)}px`;
  list.top = upward ? "" : `${box.bottom + gap}px`;
  list.bottom = upward ? `${window.innerHeight - box.top + gap}px` : "";
}

function openList() {
  if (isOpen() || elements.saved.disabled) return;
  [...elements.savedList.children].forEach((item, position) => {
    item.setAttribute("aria-selected", String(summaries[position].name === chosenName));
  });
  elements.savedList.hidden = false;
  elements.saved.setAttribute("aria-expanded", "true");
  placeList();
  const chosen = summaries.findIndex((item) => item.name === chosenName);
  setActive(chosen >= 0 ? chosen : 0);
}

function closeList(focus = true) {
  if (!isOpen()) return;
  elements.savedList.hidden = true;
  elements.saved.setAttribute("aria-expanded", "false");
  setActive(-1);
  if (focus) elements.saved.focus();
}

function choose(index) {
  closeList();
  const { name } = summaries[index];
  chosenName = name;
  showChosen();
  openSaved(name);
}

async function openSaved(name) {
  const opened = await openFromResponse(
    fetch(`/api/matches/${encodeURIComponent(name)}`),
    `${name}.pgn`,
  );
  if (!opened && chosenName === name) {
    chosenName = null;
    showChosen();
  }
}

async function openFile(file) {
  const text = await file.text();
  const opened = await openFromResponse(
    fetch("/api/pgn", { method: "POST", headers: { "Content-Type": "text/plain" }, body: text }),
    file.name,
  );
  // A partida do computador aparece no gatilho, no lugar da escolha da lista.
  chosenName = null;
  if (opened) setTrigger(`${file.name} (do computador)`);
  else showChosen();
}

async function loadSavedMatches() {
  try {
    summaries = (await (await fetch("/api/matches")).json()).matches;
  } catch {
    summaries = [];
    setTrigger("Não deu para listar as partidas", "", true);
    elements.saved.disabled = true;
    showNoGame();
    return;
  }
  hasSavedMatches = summaries.length > 0;
  buildList();
  if (hasSavedMatches) showChosen();
  else setTrigger("Nenhuma partida em runs/matches", "", true);
  elements.saved.disabled = !hasSavedMatches;
  if (match === null && elements.error.hidden) showNoGame();
}

// Eventos

elements.saved.addEventListener("click", () => (isOpen() ? closeList() : openList()));

// ↑ ↓ movem, Enter escolhe, Esc fecha; com a lista fechada, ↑ ↓ Enter e espaço a abrem.
elements.saved.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  const last = summaries.length - 1;
  if (!isOpen()) {
    if (!["ArrowDown", "ArrowUp", "Enter", " "].includes(event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    openList();
    return;
  }
  const moves = {
    ArrowDown: Math.min(last, activeIndex + 1),
    ArrowUp: Math.max(0, activeIndex - 1),
    Home: 0,
    End: last,
    PageDown: Math.min(last, activeIndex + 5),
    PageUp: Math.max(0, activeIndex - 5),
  };
  if (event.key in moves) setActive(moves[event.key]);
  else if (event.key === "Enter" || event.key === " ") {
    if (activeIndex >= 0) choose(activeIndex);
  } else if (event.key === "Escape") closeList();
  else if (event.key === "Tab") {
    closeList(false);
    return;
  } else return;
  event.preventDefault();
  event.stopPropagation();
});

// Clique fora fecha; a janela mudar de tamanho ou rolar reposiciona a lista.
document.addEventListener("mousedown", (event) => {
  if (isOpen() && !event.target.closest("#saved, #saved-list")) closeList(false);
});
window.addEventListener("resize", () => isOpen() && placeList());
window.addEventListener(
  "scroll",
  (event) => isOpen() && event.target !== elements.savedList && placeList(),
  true,
);
elements.saved.addEventListener("blur", () => closeList(false));
// mousedown na lista não tira o foco do gatilho enquanto se escolhe.
elements.savedList.addEventListener("mousedown", (event) => event.preventDefault());

for (const button of [elements.openFile, elements.openOther]) {
  button.addEventListener("click", () => elements.file.click());
}

elements.file.addEventListener("change", () => {
  const [file] = elements.file.files;
  // Limpa a escolha para o mesmo arquivo poder ser aberto de novo.
  elements.file.value = "";
  if (file) openFile(file);
});

elements.first.addEventListener("click", () => goTo(0));
elements.prev.addEventListener("click", () => goTo(ply - 1));
elements.next.addEventListener("click", () => goTo(ply + 1));
elements.last.addEventListener("click", () => goTo(match.plies.length));

// ← → avançam e voltam, Home e End vão ao início e ao fim; um campo focado fica com as setas.
document.addEventListener("keydown", (event) => {
  if (match === null || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.target.closest?.("select, input, textarea, [contenteditable]")) return;
  const targets = {
    ArrowLeft: ply - 1,
    ArrowRight: ply + 1,
    Home: 0,
    End: match.plies.length,
  };
  if (!(event.key in targets)) return;
  event.preventDefault();
  goTo(targets[event.key]);
});

loadSavedMatches();
