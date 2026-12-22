import {
  Chessboard,
  COLOR,
  FEN,
  INPUT_EVENT_TYPE,
} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/src/Chessboard.js";
import {
  Markers,
  MARKER_TYPE,
} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/src/extensions/markers/Markers.js";
import {
  PromotionDialog,
  PROMOTION_DIALOG_RESULT_TYPE,
} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/src/extensions/promotion-dialog/PromotionDialog.js";

const ASSETS_URL = "https://cdn.jsdelivr.net/npm/cm-chessboard@8.15.8/assets/";

const elements = {
  color: document.getElementById("color"),
  opponentKind: document.getElementById("opponent-kind"),
  runField: document.getElementById("run-field"),
  run: document.getElementById("run"),
  generationField: document.getElementById("generation-field"),
  generation: document.getElementById("generation"),
  setup: document.getElementById("setup"),
  newGame: document.getElementById("new-game"),
  status: document.getElementById("status"),
  downloadPgn: document.getElementById("download-pgn"),
};

const board = new Chessboard(document.getElementById("board"), {
  position: FEN.start,
  assetsUrl: ASSETS_URL,
  style: { pieces: { file: "pieces/standard.svg" } },
  extensions: [{ class: Markers }, { class: PromotionDialog, props: { language: "en" } }],
});

// Estado da partida em andamento.
let myColor = COLOR.white;
let currentFen = FEN.start;
// Lances legais da vez do jogador, agrupados pela casa de origem; vazio fora da vez.
let legalByFrom = new Map();
let pgn = null;
let runs = [];
let chain = Promise.resolve();

const socket = new WebSocket(
  `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/game`,
);

// Lances

function groupLegalMoves(ucis) {
  const grouped = new Map();
  for (const uci of ucis) {
    const move = { from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci.slice(4) || undefined };
    if (!grouped.has(move.from)) grouped.set(move.from, []);
    grouped.get(move.from).push(move);
  }
  return grouped;
}

function sendMove(uci) {
  legalByFrom = new Map();
  socket.send(JSON.stringify({ type: "move", uci }));
}

function onMoveInput(event) {
  switch (event.type) {
    case INPUT_EVENT_TYPE.moveInputStarted: {
      const moves = legalByFrom.get(event.squareFrom);
      if (!moves) return false;
      board.addLegalMovesMarkers(moves);
      return true;
    }
    case INPUT_EVENT_TYPE.validateMoveInput: {
      const moves = (legalByFrom.get(event.squareFrom) ?? []).filter(
        (move) => move.to === event.squareTo,
      );
      if (moves.length === 0) return false;
      const uci = event.squareFrom + event.squareTo;
      if (!moves[0].promotion) {
        sendMove(uci);
        return true;
      }
      board.showPromotionDialog(event.squareTo, myColor, (result) => {
        if (result.type === PROMOTION_DIALOG_RESULT_TYPE.pieceSelected) {
          board.setPiece(event.squareTo, result.piece);
          sendMove(uci + result.piece.charAt(1));
        } else {
          board.setPosition(currentFen, true);
        }
      });
      return true;
    }
    case INPUT_EVENT_TYPE.moveInputCanceled:
    case INPUT_EVENT_TYPE.moveInputFinished:
      board.removeLegalMovesMarkers();
      return undefined;
  }
  return undefined;
}

// Tabuleiro

function markLastMove(uci) {
  board.removeMarkers(MARKER_TYPE.square);
  if (uci) {
    board.addMarker(MARKER_TYPE.square, uci.slice(0, 2));
    board.addMarker(MARKER_TYPE.square, uci.slice(2, 4));
  }
}

async function showPosition(fen, lastMove) {
  currentFen = fen;
  markLastMove(lastMove);
  await board.setPosition(fen, true);
}

async function resetBoard(color) {
  myColor = color;
  legalByFrom = new Map();
  pgn = null;
  elements.downloadPgn.disabled = true;
  currentFen = FEN.start;
  board.disableMoveInput();
  board.removeMarkers();
  await board.setOrientation(color);
  await board.setPosition(FEN.start);
  board.enableMoveInput(onMoveInput, color);
}

// Mensagens do servidor

async function onState(message) {
  await showPosition(message.fen, message.last_move);
  const myTurn =
    message.turn === (myColor === COLOR.white ? "white" : "black") &&
    message.legal_moves.length > 0;
  legalByFrom = myTurn ? groupLegalMoves(message.legal_moves) : new Map();
  elements.status.textContent = myTurn ? "Sua vez" : "Vez do bot";
}

async function onEnd(message) {
  legalByFrom = new Map();
  await showPosition(message.fen, message.last_move);
  pgn = message.pgn;
  elements.downloadPgn.disabled = false;
  elements.status.textContent = `${message.message} (${message.result})`;
}

function onMessage(message) {
  switch (message.type) {
    case "state":
      return onState(message);
    case "end":
      return onEnd(message);
    case "error":
      elements.status.textContent = message.message;
      return undefined;
  }
  return undefined;
}

socket.addEventListener("open", () => {
  elements.newGame.disabled = false;
  elements.status.textContent = "Escolha a cor e o adversário e comece uma nova partida.";
});

socket.addEventListener("message", (event) => {
  const message = JSON.parse(event.data);
  chain = chain.then(() => onMessage(message)).catch(console.error);
});

socket.addEventListener("close", () => {
  elements.newGame.disabled = true;
  legalByFrom = new Map();
  elements.status.textContent = "Conexão perdida. Recarregue a página.";
});

// Tela

// Opção da geração, com o Elo que a liga gravou no campeão, se ele jogou:
// "Geração 40 · Elo 812".
function generationOption(run, generation) {
  const recorded = run.elos?.[generation];
  if (recorded === undefined) return new Option(`Geração ${generation}`, generation);
  const label = `Geração ${generation} · Elo ${Math.round(recorded.elo)}`;
  const option = new Option(label, generation);
  option.title = `Elo da rodada em que entrou na liga (âncora: ${recorded.anchor})`;
  return option;
}

function fillGenerations() {
  const run = runs.find((item) => item.name === elements.run.value);
  elements.generation.replaceChildren(
    ...(run?.generations ?? []).map((generation) => generationOption(run, generation)),
  );
  elements.generation.value = String(run?.generations.at(-1));
}

function updateOpponentFields() {
  const champion = elements.opponentKind.value === "champion";
  elements.runField.hidden = !champion;
  elements.generationField.hidden = !champion;
}

function selectedOpponent() {
  if (elements.opponentKind.value === "random") return { kind: "random" };
  return {
    kind: "champion",
    run: elements.run.value,
    generation: Number(elements.generation.value),
  };
}

async function loadOpponents() {
  const response = await fetch("/api/opponents");
  const data = await response.json();
  runs = data.runs;
  elements.opponentKind.options[0].text = data.random.name;
  elements.opponentKind.options[1].disabled = runs.length === 0;
  elements.run.replaceChildren(...runs.map((run) => new Option(run.name, run.name)));
  fillGenerations();
}

elements.opponentKind.addEventListener("change", updateOpponentFields);
elements.run.addEventListener("change", fillGenerations);

elements.setup.addEventListener("submit", async (event) => {
  event.preventDefault();
  const color = elements.color.value === "white" ? COLOR.white : COLOR.black;
  chain = chain
    .then(async () => {
      await resetBoard(color);
      elements.status.textContent = "Iniciando a partida...";
      socket.send(
        JSON.stringify({
          type: "new",
          color: elements.color.value,
          opponent: selectedOpponent(),
        }),
      );
    })
    .catch(console.error);
});

elements.downloadPgn.addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([pgn], { type: "application/x-chess-pgn" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "partida.pgn";
  link.click();
  URL.revokeObjectURL(url);
});

elements.newGame.disabled = true;
loadOpponents();
updateOpponentFields();
