"use client";
import { useState, useRef, useEffect } from "react";
import {
  ArrowRight,
  ArrowLeft,
  FileText,
  Image as Picture,
  CodeXml,
  LockKeyhole,
  ShieldCheck,
  Download,
  ScanLine,
  Upload,
  Plus,
  FileCheck2,
  X,
  History,
  LoaderCircle,
  FlaskConical,
  Info,
  FolderGit2,
  FingerprintPattern,
} from "lucide-react";

const modes = {
  image: {
    label: "Image",
    icon: Picture,
    types: ".jpg,.jpeg,.png,.webp",
    hint: "JPG, PNG or WebP",
    action: "Drop an image here",
    note: "Find repeated regions, inspect provenance or compare two images.",
  },
  code: {
    label: "Code",
    icon: CodeXml,
    types:
      ".zip,.py,.js,.jsx,.ts,.tsx,.java,.cpp,.c,.cs,.go,.rs,.rb,.php,.swift,.lua,.gd,.kt,.html,.css,.sql,.sh,.dart,.vue,.mjs",
    hint: "Source file or project ZIP",
    action: "Drop source code here",
    note: "Compare source files and check recorded AI contributions.",
  },
  document: {
    label: "Document",
    icon: FileText,
    types: ".pdf,.docx,.md,.txt",
    hint: "PDF, DOCX, TXT or Markdown",
    action: "Drop a document here",
    note: "Read scans, check PDF signatures and compare drafts.",
  },
};
type Mode = keyof typeof modes;
type Pair = [string, string];
type Report = {
  title: string;
  summary: string;
  metrics: Pair[];
  findings: Pair[];
  limits: string[];
  previews: Pair[];
  rows: Pair[];
  ocr_preview?: Pair[];
};
function sample(value: string) {
  const c = document.createElement("canvas");
  c.width = 850;
  c.height = 440;
  const x = c.getContext("2d")!;
  x.fillStyle = "#17263e";
  x.fillRect(0, 0, 850, 440);
  x.fillStyle = "#adf1d3";
  x.fillRect(545, 0, 305, 440);
  x.fillStyle = "#17263e";
  for (let i = 0; i < 9; i++) {
    x.beginPath();
    x.arc(770, 230, 45 + i * 23, 0, Math.PI * 2);
    x.lineWidth = 9;
    x.strokeStyle = "#28585e";
    x.stroke();
  }
  x.fillStyle = "#adf1d3";
  x.font = "bold 20px monospace";
  x.fillText("EXAMPLE   /   STORE 01", 56, 82);
  x.fillStyle = "white";
  x.font = "bold 52px sans-serif";
  x.fillText("Studio headphones", 53, 188);
  x.font = "bold 76px monospace";
  x.fillText("INR " + value, 52, 312);
  x.font = "22px sans-serif";
  x.fillText("Wireless   /   Black", 56, 380);
  return new Promise<File>((resolve) =>
    c.toBlob((b) =>
      resolve(new File([b!], "price-" + value + ".png", { type: "image/png" })),
    ),
  );
}
function Illustration({ mode }: { mode: Mode }) {
  const Icon = modes[mode].icon;
  return (
    <div className="art" aria-hidden>
      <span className="sheet back">
        <FileText />
      </span>
      <span className="sheet back2">
        <CodeXml />
      </span>
      <span className="sheet front">
        <Icon size={32} />
      </span>
      <span className="laser" />
    </div>
  );
}
function download(report: Report) {
  const url = URL.createObjectURL(
    new Blob(
      [
        JSON.stringify(
          {
            ...report,
            rows: undefined,
            files: undefined,
            previews: undefined,
            ocr_preview: undefined,
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    ),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = "tracengine-summary.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export default function Home() {
  const [mode, setMode] = useState<Mode>("image"),
    [file, setFile] = useState<File>(),
    [other, setOther] = useState<File>(),
    [repo, setRepo] = useState(""),
    [remote, setRemote] = useState(false),
    [tolerance, setTolerance] = useState(26),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [result, setResult] = useState<Report>(),
    [preview, setPreview] = useState(0),
    [drag, setDrag] = useState(false),
    [estimate, setEstimate] = useState(false),
    [canUseV3, setCanUseV3] = useState(false),
    [canUseV4, setCanUseV4] = useState(false),
    [canUseV5, setCanUseV5] = useState(false),
    [canUseV61, setCanUseV61] = useState(false),
    [canUseV6, setCanUseV6] = useState(false),
    [detector, setDetector] = useState("v2"),
    [model, setModel] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null),
    info = useRef<HTMLDialogElement>(null);
  const m = modes[mode],
    code = mode === "code";
  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((j) => {
        setModel(!!j.model_enabled);
        setCanUseV3(!!j.image_v3);
        setCanUseV4(!!j.image_v4);
        setCanUseV5(!!j.image_v5);
        setCanUseV6(!!j.image_v6);
        setCanUseV61(!!j.image_v61);
      })
      .catch(() => {});
  }, []);
  function reset(next = mode) {
    setMode(next);
    setEstimate(false);
    setDetector("v2");
    setFile(undefined);
    setOther(undefined);
    setRepo("");
    setRemote(false);
    setTolerance(26);
    setError("");
    setResult(undefined);
    setPreview(0);
    setDrag(false);
  }
  function pick(f?: File, second = false) {
    if (!f) return;
    const allowed = second && code ? m.types + ",.json" : m.types;
    if (
      !allowed.split(",").some((k) => f.name.toLowerCase().endsWith(k)) ||
      !f.size ||
      f.size >
        (second && code && f.name.toLowerCase().endsWith(".json") ? 1 : 15) *
          1048576
    ) {
      setError(
        "Choose a nonempty " +
          (second && code
            ? "source file or ZIP up to 15 MiB, or a JSON trace up to 1 MiB."
            : m.hint + " file up to 15 MiB."),
      );
      return;
    }
    setError("");
    if (second) setOther(f);
    else setFile(f);
  }
  async function run(demo = false) {
    setError("");
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append("kind", mode);
      if (!demo && estimate && mode !== "document") fd.append("estimate", "1");
      if (!demo && estimate && mode === "image" && detector !== "v2")
        fd.append("detector", detector);
      fd.append("threshold", String(demo ? 26 : tolerance));
      if (demo) {
        reset(mode);
        if (mode === "image") {
          fd.append("file", await sample("7,299"));
          fd.append("reference", await sample("1,299"));
        }
        if (mode === "document") {
          fd.append(
            "file",
            new File(["Invoice #248\nTotal due INR 7299"], "invoice.txt"),
          );
          fd.append(
            "reference",
            new File(["Invoice #248\nTotal due INR 1299"], "reference.txt"),
          );
        }
        if (code) {
          fd.append(
            "file",
            new File(
              ["# Example\ndef square(n):\n    return n * n\n"],
              "sample.py",
            ),
          );
          fd.append(
            "trace",
            new File(
              [
                JSON.stringify({
                  files: [
                    {
                      path: "sample.py",
                      conversations: [
                        {
                          contributor: { type: "ai" },
                          ranges: [{ start_line: 2, end_line: 3 }],
                        },
                      ],
                    },
                  ],
                }),
              ],
              "trace.json",
            ),
          );
        }
      } else {
        if (remote) fd.append("repo", repo);
        else if (file) fd.append("file", file);
        if (other)
          fd.append(
            code && other.name.toLowerCase().endsWith(".json")
              ? "trace"
              : "reference",
            other,
          );
      }
      const res = await fetch("/api/scans", {
        method: "POST",
        headers: { "X-Tracengine": "1" },
        body: fd,
        signal: AbortSignal.timeout(60000),
      });
      const json = await res.json();
      if (!res.ok) throw Error(json.detail || "Scan failed.");
      setPreview(0);
      setResult(json);
      window.scrollTo(0, 0);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Scan unavailable.");
    } finally {
      setBusy(false);
    }
  }
  const chosen = remote ? !!repo.trim() : !!file;
  function row(f: File, second = false) {
    return (
      <div className="chosen">
        <FileCheck2 />
        <div>
          <small>
            {second
              ? code && f.name.toLowerCase().endsWith(".json")
                ? "Trace record"
                : "Reference"
              : "Submitted file"}
          </small>
          <b>{f.name}</b>
        </div>
        <button
          type="button"
          aria-label={"Remove " + f.name}
          onClick={() => {
            if (second) setOther(undefined);
            else {
              setFile(undefined);
              setOther(undefined);
            }
            setError("");
          }}
        >
          <X size={19} />
        </button>
      </div>
    );
  }
  return (
    <>
      <header>
        <nav>
          <button
            className="brand"
            disabled={busy}
            onClick={() => reset("image")}
          >
            <span>
              <FingerprintPattern size={24} />
            </span>
            Tracengine
          </button>
          <div>
            <button onClick={() => dialog.current?.showModal()}>
              How it works
            </button>
            <button onClick={() => info.current?.showModal()}>
              <LockKeyhole size={15} />
              Privacy
            </button>
          </div>
        </nav>
      </header>
      <main>
        {!result ? (
          <>
            <div className="intro">
              <h1>
                See what’s <em>changed.</em>
              </h1>
              <p>{m.note}</p>
            </div>
            <form
              className="panel"
              onSubmit={(e) => {
                e.preventDefault();
                run();
              }}
            >
              <fieldset disabled={busy}>
                <div className="tabs">
                  {(Object.keys(modes) as Mode[]).map((k) => {
                    const Icon = modes[k].icon;
                    return (
                      <button
                        type="button"
                        key={k}
                        aria-pressed={mode === k}
                        onClick={() => {
                          if (k !== mode) reset(k);
                        }}
                      >
                        <Icon size={19} />
                        {modes[k].label}
                      </button>
                    );
                  })}
                </div>
                {remote ? (
                  <div className="remote">
                    <label>
                      Public GitHub repository
                      <input
                        autoFocus
                        placeholder="owner/repository"
                        value={repo}
                        onChange={(e) => setRepo(e.target.value)}
                      />
                    </label>
                    <p>
                      Fetch the latest public snapshot and up to 30 commits from
                      GitHub.
                    </p>
                  </div>
                ) : file ? (
                  row(file)
                ) : (
                  <label
                    className={"drop " + (drag ? "drag" : "")}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDrag(true);
                    }}
                    onDragLeave={() => setDrag(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setDrag(false);
                      if (!busy) pick(e.dataTransfer.files[0]);
                    }}
                  >
                    <input
                      className="sr"
                      aria-label="Choose file"
                      type="file"
                      accept={m.types}
                      onChange={(e) => {
                        pick(e.target.files?.[0]);
                        e.target.value = "";
                      }}
                    />
                    <Illustration mode={mode} />
                    <strong>{m.action}</strong>
                    <p>{m.hint} · up to 15 MiB</p>
                    <span className="primary">
                      <Upload size={17} />
                      Choose file
                    </span>
                  </label>
                )}
                {code && (
                  <button
                    type="button"
                    className="alt"
                    onClick={() => {
                      reset(mode);
                      setRemote(!remote);
                    }}
                  >
                    <FolderGit2 size={18} />
                    {remote
                      ? "Use a file instead"
                      : "Import a public GitHub repo"}
                  </button>
                )}
                {chosen && (
                  <>
                    {other ? (
                      row(other, true)
                    ) : (
                      <label className="add">
                        <input
                          aria-label="Add comparison"
                          className="sr"
                          type="file"
                          accept={code ? m.types + ",.json" : m.types}
                          onChange={(e) => {
                            pick(e.target.files?.[0], true);
                            e.target.value = "";
                          }}
                        />
                        <Plus size={18} />
                        {code
                          ? "Add reference or Agent Trace JSON"
                          : "Add reference for comparison"}{" "}
                        <small>Optional</small>
                      </label>
                    )}
                    {mode === "image" && other && (
                      <label className="range">
                        Tolerance
                        <input
                          type="range"
                          min={5}
                          max={80}
                          value={tolerance}
                          onChange={(e) => setTolerance(+e.target.value)}
                        />
                        {tolerance}/255
                      </label>
                    )}
                    {mode !== "document" && (
                      <label className="probe">
                        <input
                          type="checkbox"
                          checked={estimate}
                          onChange={(e) => {
                            setEstimate(e.target.checked);
                            setDetector("v2");
                          }}
                        />
                        <span>
                          Include experimental AI analysis
                          <small>
                            {code
                              ? "Python only. Style estimates are separate from recorded authorship."
                              : "For photos. Review scores can be wrong and do not measure a percentage of AI use."}
                          </small>
                        </span>
                      </label>
                    )}
                    {estimate &&
                      (canUseV3 ||
                        canUseV4 ||
                        canUseV5 ||
                        canUseV6 ||
                        canUseV61) &&
                      mode === "image" && (
                        <label className="probe detector">
                          Image detector
                          <select
                            value={detector}
                            onChange={(e) => setDetector(e.target.value)}
                          >
                            <option value="v2">v2 · Standard</option>
                            {canUseV3 && (
                              <option value="v3">
                                v3 · Transformer preview
                              </option>
                            )}
                            {canUseV4 && (
                              <option value="v4">
                                v4 · Texture and transformer preview
                              </option>
                            )}
                            {canUseV5 && (
                              <option value="v5">
                                v5 · Frequency and vision preview
                              </option>
                            )}
                            {canUseV6 && (
                              <option value="v6">
                                v6 · Multiscale photo preview
                              </option>
                            )}
                            {canUseV61 && (
                              <option value="v6.1">
                                v6.1 · Contrastive research preview
                              </option>
                            )}
                          </select>
                          {detector === "v6.1" && (
                            <small>
                              Noncommercial research only. V6.1 missed 43% of AI
                              images and flagged 44 of 259 real WildFake photos.
                              Check the source before acting.
                            </small>
                          )}
                          {detector === "v6" && (
                            <small>
                              V6 flagged 248 of 259 real WildFake photos in
                              testing. A flag can be wrong. Check the source
                              before acting.
                            </small>
                          )}
                          {detector === "v5" && (
                            <small>
                              V5 missed nearly half of AI images in testing. It
                              can withhold a score or flag conventional edits.
                              Check the original and its source.
                            </small>
                          )}
                          {detector === "v4" && (
                            <small>
                              Experimental. Results vary by generator and image
                              quality. A low score leaves the origin uncertain.
                            </small>
                          )}
                        </label>
                      )}
                    {!busy && (
                      <button className="primary full" type="submit">
                        Analyze{" "}
                        {remote
                          ? "repository"
                          : other && !code
                            ? "files"
                            : "file"}
                        <ArrowRight size={17} />
                      </button>
                    )}
                  </>
                )}
                {busy && (
                  <div className="working" role="status">
                    <LoaderCircle className="spin" />
                    Inspecting evidence…
                  </div>
                )}
                {error && <p role="alert">{error}</p>}
                <div className="foot">
                  <span>
                    <ShieldCheck size={16} />
                    No saved history
                  </span>
                  <button type="button" onClick={() => run(true)}>
                    Try an example <ArrowRight size={15} />
                  </button>
                </div>
              </fieldset>
            </form>
            <p className="caption">
              <Info size={15} />
              {mode === "image"
                ? model && !(detector !== "v2" && estimate)
                  ? "Experimental CPU model enabled. Scores are uncalibrated."
                  : "AI analysis is optional. Files are processed on this server."
                : code
                  ? "Attribution needs a trace record. Code is never run."
                  : "English OCR for scanned PDFs. Signatures are checked offline."}
            </p>
          </>
        ) : (
          <article className="report">
            <div className="bar">
              <button
                onClick={() => {
                  setResult(undefined);
                  setError("");
                }}
              >
                <ArrowLeft size={17} />
                Back
              </button>
              <button onClick={() => download(result)}>
                <Download size={17} />
                Export summary
              </button>
              <button onClick={() => reset()}>
                Clear
                <X size={16} />
              </button>
            </div>
            <section className="panel">
              <div className="eyebrow">
                <ScanLine size={18} />
                {m.label} report
              </div>
              <h2>{result.title}</h2>
              <p>{result.summary}</p>
              <div className="stats">
                {result.metrics.map(([a, b]) => (
                  <div key={a}>
                    <small>{a}</small>
                    <strong>{b}</strong>
                  </div>
                ))}
              </div>
              {result.previews.length > 0 && (
                <>
                  <div className="switch">
                    {result.previews.map(([n], i) => (
                      <button
                        key={n}
                        aria-pressed={preview === i}
                        onClick={() => setPreview(i)}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                  <img
                    className="preview"
                    alt={result.previews[preview][0]}
                    src={result.previews[preview][1]}
                  />
                </>
              )}
              {result.findings.map(([a, b]) => (
                <div className="finding" key={a}>
                  <b>{a}</b>
                  <p>{b}</p>
                </div>
              ))}
              {result.ocr_preview?.length ? (
                <details className="ocr">
                  <summary>Review OCR text</summary>
                  <p>
                    First 6,000 characters per recovered page. Confirm names and
                    numbers against the scan.
                  </p>
                  {result.ocr_preview.map(([page, text]) => (
                    <div key={page}>
                      <b>{page}</b>
                      <pre>{text}</pre>
                    </div>
                  ))}
                </details>
              ) : null}
              {result.rows.length > 0 && (
                <div className="rows">
                  {result.rows.map(([a, b], i) => (
                    <div key={i}>
                      <b>{a}</b>
                      <span>{b}</span>
                    </div>
                  ))}
                </div>
              )}
              <aside>
                <b>What this can tell you</b>
                {result.limits.map((s) => (
                  <p key={s}>{s}</p>
                ))}
              </aside>
              <button className="primary full" onClick={() => reset()}>
                Start a new scan
                <ArrowRight size={18} />
              </button>
            </section>
          </article>
        )}
      </main>
      <dialog ref={dialog}>
        <button
          className="close"
          aria-label="Close"
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
        <h2>How it works</h2>
        <h3>
          <History /> Compare versions
        </h3>
        <p>
          Use the newer file first. Add an earlier copy to see differences. Red
          pixels mark visible changes after alignment. PDFs use page renders and
          extracted text. For a single image, red boxes identify similar patches
          that could come from copying or repetition.
        </p>
        <h3>
          <FlaskConical /> Check the evidence
        </h3>
        <p>
          Inspect declared editing actions, metadata and source attribution. A
          changed area or reported line count does not measure how much of the
          work AI did.
        </p>
        <p>
          Select Try an example to run a sample file through the same scanner.
        </p>
      </dialog>
      <dialog ref={info}>
        <button
          className="close"
          aria-label="Close"
          onClick={() => info.current?.close()}
        >
          <X />
        </button>
        <h2>Privacy</h2>
        <p>
          Files go to this Tracengine server for processing. Uploads may use
          temporary storage during a scan. The app keeps no file archive or
          report history. Public repo requests contact GitHub.
        </p>
        <p>
          Clear removes the report and file selection from this page. Exports
          stay on your device and include metadata, but omit previews, file
          lists and document excerpts.
        </p>
        <p>Only submit material you have permission to analyze.</p>
      </dialog>
    </>
  );
}
