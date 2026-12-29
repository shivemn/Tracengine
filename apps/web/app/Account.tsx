"use client";
import { useEffect, useState, useRef } from "react";
import {
  ArrowRight,
  Check,
  Clock3,
  Download,
  Trash2,
  UserRound,
  X,
  ShieldCheck,
  ExternalLink,
  RefreshCw,
} from "lucide-react";
export type User = {
  handle: string;
  limit: number;
  pro: boolean;
  state: string;
  paidUntil: number;
  cancelling: boolean;
};
export type View =
  | "login"
  | "register"
  | "recover"
  | "key"
  | "account"
  | "history"
  | "plans"
  | "delete"
  | "cancel";
type Item = {
  id: number;
  kind: string;
  title: string;
  created: number;
  metrics: Record<string, string>;
};
type Plan = { enabled: boolean; paise: number; cycles: number; test: boolean };
export async function api(path: string, body?: object) {
  const res = await fetch("/api/" + path, {
    cache: "no-store",
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Tracengine": "1" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok || !data)
    throw Error(
      typeof data?.detail === "string"
        ? data.detail
        : "Could not reach the server. Please retry.",
    );
  return data;
}
const titles = {
  login: "Welcome back",
  register: "Create your account",
  recover: "Reset your password",
  key: "Save your recovery key",
  account: "Your account",
  history: "Scan history",
  plans: "Choose your plan",
  delete: "Delete account?",
  cancel: "Cancel subscription?",
};
export function Account({
  initial,
  user,
  setUser,
  close,
}: {
  initial: View;
  user?: User;
  setUser: (user?: User) => void;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [view, setView] = useState(initial),
    [key, setKey] = useState(""),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [items, setItems] = useState<Item[]>(),
    [plan, setPlan] = useState<Plan>(),
    [confirm, setConfirm] = useState<number>(),
    [next, setNext] = useState<View>(
      initial === "history" ? "history" : "account",
    ),
    [message, setMessage] = useState("");
  const active =
    user && !["completed", "none", "expired", "cancelled"].includes(user.state);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  useEffect(() => {
    let live = true;
    if (view === "history" && user)
      api("history")
        .then((items) => {
          if (live) setItems(items);
        })
        .catch((e) => {
          if (live) setError(e.message);
        });
    if (view === "plans")
      api("billing/plan")
        .then((p) => {
          if (live) setPlan(p);
        })
        .catch((e) => {
          if (live) setError(e.message);
        });
    return () => {
      live = false;
    };
  }, [view, user]);
  function go(v: View) {
    setError("");
    setMessage("");
    setConfirm(undefined);
    setView(v);
  }
  async function run(fn: () => Promise<void>) {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Try again.");
    } finally {
      setBusy(false);
    }
  }
  async function billing(action: string) {
    const data = await api("billing/" + action, {});
    setUser(data.user);
    if (data.url) {
      window.location.assign(data.url);
      return;
    }
    go("account");
    setMessage(
      action === "cancel"
        ? "Cancellation received."
        : "Subscription status updated.",
    );
  }
  const sign = () => {
    setNext(view === "plans" ? "plans" : "history");
    go("login");
  };
  const date = (value: number) =>
    new Date(value * 1000).toLocaleString(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    });
  return (
    <dialog
      className={
        "account " + (view === "history" || view === "plans" ? "wide" : "")
      }
      ref={dialog}
      onClose={close}
      onCancel={(e) => {
        if (busy || view === "key") e.preventDefault();
      }}
      aria-labelledby="dialog-title"
    >
      {view !== "key" && (
        <button
          className="close"
          aria-label="Close"
          disabled={busy}
          onClick={() => dialog.current?.close()}
        >
          <X />
        </button>
      )}
      <div className="eyebrow">
        {view === "history" ? <Clock3 /> : <UserRound />}{" "}
        {user ? "@" + user.handle : "Tracengine"}
      </div>
      <h2 id="dialog-title">{titles[view]}</h2>
      <fieldset disabled={busy}>
        {["login", "register", "recover", "delete"].includes(view) && (
          <form
            key={view}
            className="accountForm"
            onSubmit={(e) => {
              e.preventDefault();
              const body = Object.fromEntries(new FormData(e.currentTarget));
              run(async () => {
                if (view === "delete") {
                  await api("account/delete", body);
                  setUser(undefined);
                  close();
                  return;
                }
                const data = await api("auth/" + view, body);
                setUser(data.user);
                if (data.recovery) {
                  setKey(data.recovery);
                  go("key");
                } else go(next);
              });
            }}
          >
            {view === "delete" ? (
              <p>
                All your saved summaries and sign-in details will be permanently
                removed. Enter your password to confirm.
              </p>
            ) : (
              <>
                {view === "register" && (
                  <p>
                    Save up to 10 scan summaries for free. No email required.
                  </p>
                )}
                <label>
                  Username
                  <input
                    name="handle"
                    required
                    minLength={3}
                    maxLength={32}
                    pattern="[a-zA-Z0-9_]{3,32}"
                    autoComplete="username"
                    placeholder="Letters, numbers or underscores"
                  />
                </label>
              </>
            )}
            {view === "recover" && (
              <label>
                Recovery key
                <input required name="recovery" autoComplete="off" />
              </label>
            )}
            <label>
              {view === "recover" ? "New password" : "Password"}
              <input
                name="password"
                type="password"
                required
                minLength={12}
                maxLength={128}
                autoComplete={
                  view === "recover" || view === "register"
                    ? "new-password"
                    : "current-password"
                }
                placeholder="At least 12 characters"
              />
            </label>
            <button
              className={
                view === "delete" ? "primary danger full" : "primary full"
              }
            >
              {view === "login"
                ? "Sign in"
                : view === "register"
                  ? "Create account"
                  : view === "recover"
                    ? "Reset password"
                    : "Permanently delete account"}{" "}
              <ArrowRight size={16} />
            </button>
            {view === "login" && (
              <div className="actions">
                <button type="button" onClick={() => go("register")}>
                  Create account
                </button>
                <button type="button" onClick={() => go("recover")}>
                  Forgot password?
                </button>
              </div>
            )}
            {view !== "login" && (
              <button
                type="button"
                className="alt"
                onClick={() => go(view === "delete" ? "account" : "login")}
              >
                {view === "delete" ? "Keep account" : "Back to sign in"}
              </button>
            )}
          </form>
        )}
        {view === "key" && (
          <>
            <p>
              Store this one-time key in a password manager. It’s the only way
              to recover your account and won’t be shown again.
            </p>
            <code className="key">{key}</code>
            <button
              className="primary full"
              onClick={() => {
                setKey("");
                go(next);
              }}
            >
              I’ve saved my key <Check size={16} />
            </button>
          </>
        )}
        {view === "account" && user && (
          <>
            <div className="status">
              <strong>{user.pro ? "Pro" : "Free"} plan</strong>
              <p>
                Save up to {user.limit} summaries. Files and previews are
                excluded.
              </p>
              {(active || user.pro) && (
                <p>
                  Subscription {user.state}
                  {user.cancelling ? " · Renewal cancelled" : ""}
                  {user.pro ? " · Paid through " + date(user.paidUntil) : ""}
                </p>
              )}
            </div>
            <button className="primary full" onClick={() => go("history")}>
              <Clock3 size={17} /> View scan history
            </button>
            {!user.pro && (!active || user.state === "created") && (
              <button className="alt" onClick={() => go("plans")}>
                {active ? "Resume checkout" : "Explore Pro"}
              </button>
            )}
            {active && (
              <div className="actions">
                <button onClick={() => run(() => billing("refresh"))}>
                  <RefreshCw size={15} />
                  Refresh status
                </button>
                {!user.cancelling && (
                  <button onClick={() => go("cancel")}>
                    Cancel subscription
                  </button>
                )}
              </div>
            )}
            <div className="actions">
              <button
                onClick={() =>
                  run(async () => {
                    await api("logout", {});
                    setUser(undefined);
                    close();
                  })
                }
              >
                Sign out
              </button>
              <button className="subtle" onClick={() => go("delete")}>
                Delete account
              </button>
            </div>
          </>
        )}
        {view === "cancel" && (
          <>
            <p>
              Active subscriptions keep Pro until the end of this billing
              period. Pending subscriptions are cancelled immediately. Saved
              summaries stay available, but free accounts can only add new scans
              below the 10-summary limit.
            </p>
            <button
              className="primary full danger"
              onClick={() => run(() => billing("cancel"))}
            >
              Confirm cancellation
            </button>
            <button className="alt" onClick={() => go("account")}>
              Go back
            </button>
          </>
        )}
        {view === "history" &&
          (!user ? (
            <>
              <p>
                Sign in to view saved summaries across devices. Guest scans
                leave no history here.
              </p>
              <button className="primary full" onClick={sign}>
                Sign in
              </button>
              <button className="alt" onClick={() => go("register")}>
                Create account
              </button>
            </>
          ) : items ? (
            <>
              <p>
                {items.length} of {user.limit} saved. History excludes uploads,
                filenames, OCR text and previews.
              </p>
              {!items.length ? (
                <div className="empty">
                  <ShieldCheck />
                  <h3>No saved scans yet</h3>
                  <p>
                    Choose a file and select Save scan summary before analyzing
                    it.
                  </p>
                  <button className="primary" onClick={close}>
                    Start a scan
                  </button>
                </div>
              ) : (
                <>
                  <div className="historyList">
                    {items.map((item) => (
                      <div className="historyItem" key={item.id}>
                        <details>
                          <summary>
                            {item.title}
                            <small>
                              {item.kind} · {date(item.created)}
                            </small>
                          </summary>
                          {Object.entries(item.metrics).map(([k, v]) => (
                            <p key={k}>
                              {k} · {v}
                            </p>
                          ))}
                        </details>
                        <button
                          aria-label={"Delete scan " + item.id}
                          onClick={() => setConfirm(item.id)}
                        >
                          <Trash2 size={17} />
                        </button>
                      </div>
                    ))}
                  </div>
                  {confirm === undefined && (
                    <div className="actions">
                      <button
                        onClick={() => {
                          const url = URL.createObjectURL(
                            new Blob([JSON.stringify(items, null, 2)], {
                              type: "application/json",
                            }),
                          );
                          const a = document.createElement("a");
                          a.href = url;
                          a.download = "tracengine-history.json";
                          a.click();
                          setTimeout(() => URL.revokeObjectURL(url), 2000);
                        }}
                      >
                        <Download size={16} />
                        Export history
                      </button>
                      <button onClick={() => setConfirm(0)}>
                        Clear history
                      </button>
                    </div>
                  )}
                  {confirm !== undefined && (
                    <div className="actions">
                      <button
                        className="danger primary"
                        onClick={() =>
                          run(async () => {
                            await api("history/delete/" + confirm, {});
                            setItems(
                              items.filter((i) => confirm && i.id !== confirm),
                            );
                            setConfirm(undefined);
                          })
                        }
                      >
                        {confirm
                          ? "Delete this scan"
                          : "Delete all saved scans"}
                      </button>
                      <button onClick={() => setConfirm(undefined)}>
                        Cancel
                      </button>
                    </div>
                  )}
                </>
              )}
              <button className="alt" onClick={() => go("account")}>
                Account settings
              </button>
            </>
          ) : (
            !error && <p>Loading history…</p>
          ))}
        {view === "plans" && plan && (
          <>
            <div className="plans">
              {[false, true].map((pro) => (
                <section className={pro ? "premium" : ""} key={String(pro)}>
                  <h3>{pro ? "Pro" : "Free"}</h3>
                  <strong>
                    {pro
                      ? new Intl.NumberFormat("en-IN", {
                          style: "currency",
                          currency: "INR",
                          minimumFractionDigits: 0,
                        }).format(plan.paise / 100)
                      : "₹0"}
                  </strong>
                  {pro && <small> / month</small>}
                  <p>All three scanners</p>
                  <p>JSON exports</p>
                  <p>{pro ? "500" : "10"} saved summaries</p>
                </section>
              ))}
            </div>
            {plan.enabled ? (
              <p>
                {plan.test ? "Test mode. " : ""}Monthly for up to {plan.cycles}{" "}
                payments through Razorpay. Cancel renewal from your account.
                After checkout, return here and refresh your account status.
              </p>
            ) : (
              <p>
                Paid checkout isn’t enabled on this server. Free scans are
                available now.
              </p>
            )}
            {user?.pro || (active && user?.state !== "created") ? (
              <button className="primary full" onClick={() => go("account")}>
                Manage plan
              </button>
            ) : plan.enabled ? (
              <button
                className="primary full"
                onClick={() => (user ? run(() => billing("checkout")) : sign())}
              >
                {user
                  ? active
                    ? "Resume checkout"
                    : "Subscribe to Pro"
                  : "Sign in to subscribe"}
                <ExternalLink size={16} />
              </button>
            ) : (
              <button className="primary full" onClick={close}>
                Continue for free
              </button>
            )}
          </>
        )}
        {message && <p role="status">{message}</p>}
        {error && <p role="alert">{error}</p>}
        {busy && <p role="status">Working…</p>}
      </fieldset>
    </dialog>
  );
}
