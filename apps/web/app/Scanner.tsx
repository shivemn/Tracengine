"use client";
import { useState, useRef, useEffect } from "react";
import {
  ArrowRight,
  ArrowLeft,
  FileText,
  Image as Picture,
  CodeXml,
  LockKeyhole,
  ChevronDown,
  Menu,
  Clock3,
  UserRound,
  ArrowUpRight,
  Sparkles,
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
  FolderGit2,
} from "lucide-react";

import { Account, api, User, View } from "./Account";
import { Artwork, Waves } from "./Artwork";
import { tools, Tool, Mode } from "./catalog";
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

type Pair = [string, string];
type Report = {
  saved?: boolean;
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
export default function Scanner({ tool }: { tool?: Tool }) {
  const [view, setView] = useState<View>(),
    [user, setUser] = useState<User>(),
    [save, setSave] = useState(false),
    [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  function changeUser(u?: User) {
    setUser(u);
    setSave(false);
  }
  function show(v: View) {
    setOpen(false);
    setView(v);
  }
  useEffect(() => {
    let live = true;
    function load() {
      api("account")
        .then((data) => {
          if (live) {
            setUser(data.user ?? undefined);
            setSave(false);
          }
        })
        .catch(() => {});
    }
    function outside(event: PointerEvent) {
      if (!menu.current?.contains(event.target as Node)) setOpen(false);
    }
    function escape(event: KeyboardEvent) {
      if (event.key === "Escape") setOpen(false);
    }
    load();
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    window.addEventListener("pageshow", load);
    return () => {
      live = false;
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
      window.removeEventListener("pageshow", load);
    };
  }, []);
  const [mode, setMode] = useState<Mode>(tool?.mode ?? "image"),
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
    setSave(false);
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
        headers: {
          "X-Tracengine": "1",
          ...(!demo && user && save
            ? { "X-Save-Summary": "1", "X-Account": user.handle }
            : {}),
        },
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
      <a className="skip" href="#scanner">
        Skip to scanner
      </a>
      <header>
        <nav>
          <a href="/" className="brand">
            <img src="/icon.svg" alt="" width="35" height="35" />
            Tracengine
          </a>
          <div className="navLinks" ref={menu}>
            <button
              aria-label="Tools"
              aria-expanded={open}
              aria-controls="tool-list"
              onClick={() => setOpen(!open)}
              className="toolMenu"
            >
              <span>Tools</span>
              <ChevronDown size={14} />
              <Menu size={21} />
            </button>
            <button onClick={() => dialog.current?.showModal()}>
              How it works
            </button>
            <button onClick={() => show("plans")}>Pricing</button>
            <div id="tool-list" hidden={!open} className="toolList">
              {tools.map((t) => {
                const I = modes[t.mode].icon;
                return (
                  <a key={t.slug} href={"/" + t.slug + "/"}>
                    <I size={17} />
                    {t.name}
                  </a>
                );
              })}
              <div className="mobileLinks">
                <button
                  onClick={() => {
                    setOpen(false);
                    dialog.current?.showModal();
                  }}
                >
                  How it works
                </button>
                <button onClick={() => show("plans")}>Pricing</button>
              </div>
            </div>
          </div>
          <div className="navRight">
            <button
              className="historyButton"
              aria-label="Scan history"
              onClick={() => show("history")}
            >
              <Clock3 size={17} />
              <span>History</span>
            </button>
            <button
              className="sign"
              onClick={() => show(user ? "account" : "login")}
            >
              {user ? (
                <>
                  <UserRound size={16} />
                  <span>{user.handle}</span>
                </>
              ) : (
                "Sign in"
              )}
            </button>
          </div>
        </nav>
      </header>
      <Waves />
      <main id="scanner">
        {!result ? (
          <>
            <div className="intro">
              {tool ? (
                <>
                  <a className="breadcrumb" href="/">
                    Tracengine
                  </a>
                  <h1>{tool.name}</h1>
                  <p>{tool.description}</p>
                </>
              ) : (
                <>
                  <h1>
                    See beyond <em>the file.</em>
                  </h1>
                  <p>
                    Check for AI signals, uncover edits, and compare versions.
                  </p>
                </>
              )}
            </div>
            <form
              className="panel scanner"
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
                          if (k !== mode) {
                            if (tool) {
                              window.location.assign(
                                "/" +
                                  tools.find((t) => t.mode === k)!.slug +
                                  "/",
                              );
                              return;
                            }
                            reset(k);
                          }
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
                    <Artwork mode={mode} />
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
                    {user && (
                      <label className="probe">
                        <input
                          type="checkbox"
                          checked={save}
                          onChange={(e) => setSave(e.target.checked)}
                        />
                        <span>
                          Save scan summary
                          <small>
                            Save the result title and metrics to @{user.handle}.
                            Files, names and extracted text are excluded.
                          </small>
                        </span>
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
                    <LockKeyhole size={15} />
                    Files aren’t retained
                  </span>
                  <button type="button" onClick={() => run(true)}>
                    <Sparkles size={16} /> Try an example{" "}
                    <ArrowRight size={15} />
                  </button>
                </div>
              </fieldset>
            </form>
            {chosen && (
              <p className="caption">
                <ShieldCheck size={16} />
                {mode === "image"
                  ? model && detector === "v2"
                    ? "Experimental CPU model enabled. Scores are uncalibrated."
                    : "The server processes your photo. AI analysis is optional."
                  : code
                    ? "Attribution needs a trace record. Code is never run."
                    : "English OCR for scanned PDFs. Signatures are checked offline."}
              </p>
            )}
            {tool && (
              <section className="guide">
                <h2>What this check tells you</h2>
                <p>{tool.intro}</p>
                <h2>How to use it</h2>
                <ol>
                  {tool.steps.map((step) => (
                    <li key={step}>{step}</li>
                  ))}
                </ol>
                {tool.slug === "ai-image-detector" && (
                  <>
                    <h2>Detector benchmarks</h2>
                    <p>
                      V2 is the default. Research previews depend on server
                      settings. In the expanded benchmark, v6.1 flagged 44 of
                      259 real WildFake photos and missed 43% of generated
                      images overall. Check the original before acting.
                    </p>
                    <div className="versions">
                      {["v2", "v3", "v4", "v5", "v6", "v6.1"].map((v) => (
                        <a
                          key={v}
                          href={
                            "https://github.com/shivemn/Tracengine/blob/main/docs/image-" +
                            v +
                            ".md"
                          }
                        >
                          {v}
                          <ArrowUpRight size={14} />
                        </a>
                      ))}
                    </div>
                  </>
                )}
                <h2>Frequently asked questions</h2>
                {tool.faq.map(([q, a]) => (
                  <details key={q}>
                    <summary>{q}</summary>
                    <p>{a}</p>
                  </details>
                ))}
              </section>
            )}
            <section className="explore" aria-label="Explore tools">
              {(tool
                ? tools.filter(
                    (t) => t.slug !== tool.slug && t.mode === tool.mode,
                  )
                : tools.slice(0, 3)
              ).map((t) => {
                const I = modes[t.mode].icon;
                return (
                  <a
                    key={t.slug}
                    href={"/" + t.slug + "/"}
                    className={"feature " + t.mode}
                  >
                    <span>
                      <I size={20} />
                    </span>
                    <div>
                      <b>
                        {t.name} <ArrowUpRight size={14} />
                      </b>
                      <p>
                        {tool
                          ? t.intro
                          : {
                              image: "Origin, edits and AI signals",
                              code: "Source and AI attribution",
                              document: "Revisions, OCR and signatures",
                            }[t.mode]}
                      </p>
                    </div>
                  </a>
                );
              })}
            </section>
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
              {result.saved !== undefined && (
                <button className="saved" onClick={() => show("history")}>
                  <Clock3 size={16} />
                  {result.saved
                    ? "Summary saved to history"
                    : "Summary wasn’t saved. Check your sign-in or history limit."}
                  <ArrowRight size={14} />
                </button>
              )}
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
      <footer>
        <span>© 2026 Tracengine</span>
        <div>
          <button onClick={() => info.current?.showModal()}>Privacy</button>
          <a href="https://github.com/shivemn/Tracengine/tree/main/docs">
            Methodology <ArrowUpRight size={13} />
          </a>
        </div>
      </footer>
      {view && (
        <Account
          initial={view}
          user={user}
          setUser={changeUser}
          close={() => setView(undefined)}
        />
      )}
      <dialog ref={dialog} aria-label="How it works">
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
      <dialog ref={info} aria-label="Privacy">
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
          temporary storage during a scan. Public repo requests contact GitHub.
          Tracengine does not keep a file archive. Guest scans leave no saved
          summaries.
        </p>
        <p>
          Clear removes the report and file selection from this page. Exports
          stay on your device and include metadata, but omit previews, file
          lists and document excerpts.
        </p>
        <p>
          Accounts use a username, a password hash and a session cookie. If you
          opt in, a result title, scan time, file type and selected metrics stay
          in your account until deleted. Manage them in History. The payment
          provider processes checkout details. Tracengine keeps a subscription
          ID and status.
        </p>
        <p>Only submit material you have permission to analyze.</p>
      </dialog>
    </>
  );
}
