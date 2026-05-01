import React, { useEffect, useMemo, useState } from "react";

const SHAPES = {
  scalar: { kind: "scalar", rows: 1, cols: 1 },
  vector_2: { kind: "vector", rows: 2, cols: 1 },
  vector_3: { kind: "vector", rows: 3, cols: 1 },
  vector_4: { kind: "vector", rows: 4, cols: 1 },
  matrix_1x1: { kind: "matrix", rows: 1, cols: 1 },
  matrix_1x2: { kind: "matrix", rows: 1, cols: 2 },
  matrix_2x1: { kind: "matrix", rows: 2, cols: 1 },
  matrix_2x2: { kind: "matrix", rows: 2, cols: 2 },
  matrix_2x3: { kind: "matrix", rows: 2, cols: 3 },
  matrix_3x1: { kind: "matrix", rows: 3, cols: 1 },
  matrix_3x2: { kind: "matrix", rows: 3, cols: 2 },
  matrix_3x3: { kind: "matrix", rows: 3, cols: 3 },
};

function shapeFromInputType(inputType = "scalar") {
  const matrixMatch = String(inputType).match(/^matrix_(\d+)x(\d+)$/);
  if (matrixMatch) {
    return { kind: "matrix", rows: Number(matrixMatch[1]), cols: Number(matrixMatch[2]) };
  }
  return SHAPES[inputType] || SHAPES.scalar;
}

function createInitialAnswer(inputType = "scalar") {
  const shape = shapeFromInputType(inputType);
  if (shape.kind === "scalar") return "";
  return Array.from({ length: shape.rows }, () => Array.from({ length: shape.cols }, () => ""));
}

function deepCloneAnswer(answer) {
  if (Array.isArray(answer)) return answer.map((row) => (Array.isArray(row) ? [...row] : row));
  return answer;
}

function normalizeText(value) {
  return String(value ?? "")
    .replace(/\u2212/g, "-")
    .replace(/\$/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

function parseNumericLike(value) {
  const text = normalizeText(value);
  if (!text) return null;

  if (/^[+-]?\d+(?:\.\d+)?$/.test(text)) {
    return Number(text);
  }

  const fraction = text.match(/^([+-]?\d+)\s*\/\s*([+-]?\d+)$/);
  if (fraction) {
    const numerator = Number(fraction[1]);
    const denominator = Number(fraction[2]);
    if (denominator !== 0) return numerator / denominator;
  }

  return null;
}

function compareScalars(userValue, targetValue) {
  const userNumeric = parseNumericLike(userValue);
  const targetNumeric = parseNumericLike(targetValue);

  if (userNumeric !== null && targetNumeric !== null) {
    return Math.abs(userNumeric - targetNumeric) < 1e-9;
  }

  return normalizeText(userValue) === normalizeText(targetValue);
}

function compareNestedAnswers(userAnswer, targetAnswer) {
  if (Array.isArray(targetAnswer)) {
    if (!Array.isArray(userAnswer) || userAnswer.length !== targetAnswer.length) return false;
    return targetAnswer.every((targetRow, rowIndex) => {
      const userRow = userAnswer[rowIndex];
      if (Array.isArray(targetRow)) {
        if (!Array.isArray(userRow) || userRow.length !== targetRow.length) return false;
        return targetRow.every((targetCell, colIndex) => compareScalars(userRow[colIndex], targetCell));
      }
      return compareScalars(userRow, targetRow);
    });
  }

  return compareScalars(userAnswer, targetAnswer);
}

export function evaluateProblemAnswer(userAnswer, computableSolution) {
  return compareNestedAnswers(userAnswer, computableSolution);
}

function keypadForType(inputType) {
  const base = [
    ["7", "8", "9", "+"],
    ["4", "5", "6", "-"],
    ["1", "2", "3", "×"],
    ["0", ".", "/", "⌫"],
  ];

  if (inputType === "scalar") {
    return [...base, ["(", ")", "Clear", "Check"]];
  }

  if (inputType.startsWith("vector")) {
    return [...base, ["x", "y", "z", ","], ["Clear", "Check"]];
  }

  return [...base, [",", ";", "x", "y"], ["Clear", "Check"]];
}

function formatShapeLabel(inputType) {
  const matrixMatch = String(inputType).match(/^matrix_(\d+)x(\d+)$/);
  if (matrixMatch) {
    return `${matrixMatch[1]}×${matrixMatch[2]} matrix`;
  }
  switch (inputType) {
    case "scalar":
      return "Scalar answer";
    case "vector_2":
      return "2-entry vector";
    case "vector_3":
      return "3-entry vector";
    case "vector_4":
      return "4-entry vector";
    case "matrix_2x2":
      return "2×2 matrix";
    case "matrix_2x3":
      return "2×3 matrix";
    case "matrix_3x2":
      return "3×2 matrix";
    case "matrix_3x3":
      return "3×3 matrix";
    default:
      return "Answer";
  }
}

function serializeAnswer(answer) {
  if (Array.isArray(answer)) return JSON.stringify(answer);
  return String(answer ?? "");
}

function replaceFractions(text) {
  let next = String(text ?? "");
  const pattern = /\\frac\{([^{}]+)\}\{([^{}]+)\}/g;
  while (pattern.test(next)) {
    next = next.replace(pattern, "($1/$2)");
  }
  return next;
}

function formatCasesBlock(content) {
  return content
    .split(/\\+/)
    .map((row) => formatProblemText(row.replace(/\\+$/g, "").trim()))
    .filter(Boolean)
    .join("\n");
}

function formatMatrixBlock(content) {
  const rows = content
    .split(/\\+/)
    .map((row) => row.replace(/\\+$/g, "").trim())
    .filter(Boolean);
  return `[${rows
    .map((row) => `[${row.split("&").map((cell) => formatProblemText(cell).trim()).filter(Boolean).join(", ")}]`)
    .join("; ")}]`;
}

function formatProblemText(value) {
  let text = String(value ?? "");
  if (!text) return "";

  text = text.replace(/\t/g, " ").replace(/\u0008/g, "");
  text = text.replace(/\$\$(.*?)\$\$/gs, (_, inner) => formatProblemText(inner));
  text = text.replace(/\$(.*?)\$/gs, (_, inner) => formatProblemText(inner));
  text = text.replace(/\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}/gs, (_, inner) => formatMatrixBlock(inner));
  text = text.replace(/\\begin\{cases\}(.*?)\\end\{cases\}/gs, (_, inner) => formatCasesBlock(inner));
  text = replaceFractions(text);

  const replacements = [
    [/\\left/g, ""],
    [/\\right/g, ""],
    [/\\cdot/g, "·"],
    [/\\times/g, "×"],
    [/\\to/g, "->"],
    [/\\mapsto/g, "->"],
    [/\\ge/g, ">="],
    [/\\le/g, "<="],
    [/\\neq/g, "!="],
    [/\\oplus/g, "⊕"],
    [/\\odot/g, "⊙"],
    [/\\infty/g, "infinity"],
    [/\\det/g, "det"],
    [/\\ker/g, "ker"],
    [/\\dim/g, "dim"],
    [/\\text/g, ""],
    [/\\mathrm/g, ""],
    [/\\mathsf/g, ""],
  ];
  replacements.forEach(([pattern, next]) => {
    text = text.replace(pattern, next);
  });

  text = text.replace(/\\mathbb\{([A-Za-z])\}/g, "$1");
  text = text.replace(/\\mathfrak\{([A-Za-z])\}/g, "$1");
  text = text.replace(/\\vec\{([^{}]+)\}/g, "$1");
  text = text.replace(/\\begin\{[^{}]+\}/g, "");
  text = text.replace(/\\end\{[^{}]+\}/g, "");
  text = text.replace(/\\\[/g, "[").replace(/\\\]/g, "]");
  text = text.replace(/\\\\/g, "\n");
  text = text.replace(/&/g, " ");
  text = text.replace(/[{}]/g, "");
  text = text.replace(/\\([A-Za-z]+)/g, "$1");
  text = text.replace(/\\(?=[^A-Za-z])/g, "");
  text = text.replace(/\s*->\s*/g, " -> ");
  text = text.replace(/\s*>=\s*/g, " >= ");
  text = text.replace(/\s*<=\s*/g, " <= ");
  text = text.replace(/\s*!=\s*/g, " != ");
  text = text.replace(/ *\n */g, "\n");
  text = text.replace(/[ ]{2,}/g, " ");
  return text.trim();
}

export default function ProblemInterface({ problem, onSubmit }) {
  const inputType = problem?.input_type || "scalar";
  const shape = useMemo(() => shapeFromInputType(inputType), [inputType]);
  const displayQuestion = useMemo(
    () => formatProblemText(problem?.question || problem?.problem_statement || "Problem"),
    [problem?.problem_id, problem?.question, problem?.problem_statement],
  );
  const [answer, setAnswer] = useState(() => createInitialAnswer(inputType));
  const [activePath, setActivePath] = useState("scalar");
  const [result, setResult] = useState(null);

  useEffect(() => {
    setAnswer(createInitialAnswer(inputType));
    setActivePath("scalar");
    setResult(null);
  }, [problem?.problem_id, inputType]);

  const insertToken = (token) => {
    if (token === "Clear") {
      setAnswer(createInitialAnswer(inputType));
      return;
    }

    if (token === "⌫") {
      if (shape.kind === "scalar") {
        setAnswer((prev) => String(prev).slice(0, -1));
        return;
      }
      if (Array.isArray(answer)) {
        setAnswer((prev) => {
          const next = deepCloneAnswer(prev);
          const [row, col] = Array.isArray(activePath) ? activePath : [0, 0];
          next[row][col] = String(next[row][col]).slice(0, -1);
          return next;
        });
      }
      return;
    }

    if (token === "Check") {
      handleCheckAnswer();
      return;
    }

    if (shape.kind === "scalar") {
      setAnswer((prev) => `${prev}${token}`);
      return;
    }

    setAnswer((prev) => {
      const next = deepCloneAnswer(prev);
      const [row, col] = Array.isArray(activePath) ? activePath : [0, 0];
      next[row][col] = `${next[row][col]}${token}`;
      return next;
    });
  };

  const handleCheckAnswer = () => {
    if (!problem) return;
    const correct = evaluateProblemAnswer(answer, problem.computable_solution);
    const payload = {
      correct,
      user_answer: serializeAnswer(answer),
      expected: problem.computable_solution,
    };
    setResult(correct ? "correct" : "incorrect");
    onSubmit?.(payload);
  };

  const renderScalarField = () => (
    <input
      className="pi-scalar"
      type="text"
      inputMode="decimal"
      autoComplete="off"
      spellCheck={false}
      value={answer}
      onChange={(e) => setAnswer(e.target.value)}
      onFocus={() => setActivePath("scalar")}
      placeholder="Enter your answer"
      aria-label="Answer"
    />
  );

  const renderVectorField = () => (
    <div className="pi-bracket-row">
      <span className="pi-bracket">[</span>
      <div className="pi-grid pi-vector-grid">
        {answer.map((row, rowIndex) => (
          <input
            key={rowIndex}
            className="pi-cell"
            type="text"
            inputMode="decimal"
            autoComplete="off"
            spellCheck={false}
            value={row[0]}
            onChange={(e) =>
              setAnswer((prev) => {
                const next = deepCloneAnswer(prev);
                next[rowIndex][0] = e.target.value;
                return next;
              })
            }
            onFocus={() => setActivePath([rowIndex, 0])}
            placeholder="0"
            aria-label={`Vector entry ${rowIndex + 1}`}
          />
        ))}
      </div>
      <span className="pi-bracket">]</span>
    </div>
  );

  const renderMatrixField = () => (
    <div className="pi-bracket-row">
      <span className="pi-bracket">[</span>
      <div
        className="pi-grid"
        style={{
          gridTemplateColumns: `repeat(${shape.cols}, minmax(3rem, 1fr))`,
        }}
      >
        {answer.map((row, rowIndex) =>
          row.map((cell, colIndex) => (
            <input
              key={`${rowIndex}-${colIndex}`}
              className="pi-cell"
              type="text"
              inputMode="decimal"
              autoComplete="off"
              spellCheck={false}
              value={cell}
              onChange={(e) =>
                setAnswer((prev) => {
                  const next = deepCloneAnswer(prev);
                  next[rowIndex][colIndex] = e.target.value;
                  return next;
                })
              }
              onFocus={() => setActivePath([rowIndex, colIndex])}
              placeholder="0"
              aria-label={`Matrix entry ${rowIndex + 1}, ${colIndex + 1}`}
            />
          ))
        )}
      </div>
      <span className="pi-bracket">]</span>
    </div>
  );

  return (
    <div className={`pi-shell ${result === "correct" ? "pi-correct" : result === "incorrect" ? "pi-incorrect" : ""}`}>
      <style>{`
        .pi-shell {
          font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          border: 1px solid rgba(31, 41, 55, 0.12);
          border-radius: 20px;
          padding: 16px;
          background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
          color: #111827;
        }
        .pi-correct {
          box-shadow: inset 0 0 0 9999px rgba(34, 197, 94, 0.14);
        }
        .pi-incorrect {
          box-shadow: inset 0 0 0 9999px rgba(239, 68, 68, 0.14);
        }
        .pi-question {
          font-size: 1rem;
          line-height: 1.5;
          margin: 0 0 12px 0;
          white-space: pre-wrap;
        }
        .pi-answer-label {
          font-size: 0.8rem;
          font-weight: 700;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          color: #6b7280;
          margin-bottom: 8px;
        }
        .pi-answer-area {
          display: flex;
          flex-direction: column;
          gap: 12px;
        }
        .pi-scalar {
          width: 100%;
          font-size: 1rem;
          line-height: 1.25;
          padding: 0.9rem 1rem;
          border-radius: 14px;
          border: 1px solid rgba(99, 102, 241, 0.22);
          background: #fff;
          outline: none;
        }
        .pi-scalar:focus,
        .pi-cell:focus {
          border-color: rgba(99, 102, 241, 0.65);
          box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12);
        }
        .pi-bracket-row {
          display: flex;
          align-items: stretch;
          gap: 8px;
          width: 100%;
        }
        .pi-bracket {
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 2.3rem;
          line-height: 1;
          color: #4b5563;
          min-width: 1rem;
          user-select: none;
        }
        .pi-grid {
          display: grid;
          gap: 8px;
          flex: 1;
        }
        .pi-vector-grid {
          grid-template-columns: 1fr;
          min-width: 6rem;
        }
        .pi-cell {
          width: 100%;
          min-width: 3rem;
          min-height: 2.7rem;
          text-align: center;
          border-radius: 12px;
          border: 1px solid rgba(99, 102, 241, 0.18);
          background: #fff;
          font-size: 0.98rem;
          padding: 0.45rem 0.5rem;
          outline: none;
        }
        .pi-actions {
          display: flex;
          flex-wrap: wrap;
          gap: 0.5rem;
          margin-top: 4px;
        }
        .pi-key {
          border: 1px solid rgba(17, 24, 39, 0.12);
          background: #fff;
          color: #111827;
          border-radius: 12px;
          min-width: 3rem;
          min-height: 2.6rem;
          padding: 0 0.75rem;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-size: 0.92rem;
          cursor: pointer;
          transition: transform 120ms ease, box-shadow 120ms ease, border-color 120ms ease;
        }
        .pi-key:hover {
          transform: translateY(-1px);
          box-shadow: 0 4px 12px rgba(17, 24, 39, 0.08);
          border-color: rgba(99, 102, 241, 0.35);
        }
        .pi-secondary {
          background: #f8fafc;
        }
        .pi-submit {
          background: linear-gradient(180deg, #e0e7ff 0%, #c7d2fe 100%);
          border-color: rgba(99, 102, 241, 0.35);
          font-weight: 700;
        }
        .pi-feedback {
          font-size: 0.92rem;
          color: #374151;
          min-height: 1.25rem;
        }
      `}</style>

      <div className="pi-question">{displayQuestion}</div>

      <div className="pi-answer-label">{formatShapeLabel(inputType)}</div>
      <div className="pi-answer-area">
        {shape.kind === "scalar" ? renderScalarField() : shape.kind === "vector" ? renderVectorField() : renderMatrixField()}

        <div className="pi-actions" aria-label="Answer keypad">
          {keypadForType(inputType).flat().map((key) => (
            <button
              key={key}
              type="button"
              className={`pi-key ${key === "Check" ? "pi-submit" : "pi-secondary"}`}
              onClick={() => insertToken(key)}
            >
              {key}
            </button>
          ))}
        </div>

        <div className="pi-feedback">
          {result === "correct" ? "Correct." : result === "incorrect" ? "Try again." : " "}
        </div>
      </div>
    </div>
  );
}
