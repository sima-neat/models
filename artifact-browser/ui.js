// Icons, escaping, labels, and toasts shared by every view.
import { state, elements } from "./state.js";

export const icons = {
  sun: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="3.5"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>`,
  moon: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.3 15.2A8.5 8.5 0 0 1 8.8 3.7 8.5 8.5 0 1 0 20.3 15.2Z"/></svg>`,
  arrow: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>`,
  download: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m-4-4 4 4 4-4M5 20h14"/></svg>`,
  copy: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="11" height="11" rx="1.5"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg>`,
  terminal: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="m7 9 3 3-3 3m6 0h4"/></svg>`,
  external: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 5h5v5m0-5-8 8M19 14v5H5V5h5"/></svg>`,
  performance: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 19V13M12 19V5M19 19V9"/></svg>`,
  branch: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="6" cy="5" r="2.25"/><circle cx="18" cy="7" r="2.25"/><circle cx="6" cy="19" r="2.25"/><path d="M6 7.25v9.5M8.25 17c5.25-.5 3.5-8.5 7.5-9.6"/></svg>`,
  compiler: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m12 0h4M2 15h4m12 0h4M10 10h4v4h-4z"/></svg>`,
  modelType: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 8 4.5-8 4.5-8-4.5L12 3Z"/><path d="m4 12 8 4.5 8-4.5M4 16.5 12 21l8-4.5"/></svg>`,
  architecture: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="19" cy="18" r="2"/><path d="M7 12h4m0 0 6-5m-6 5 6 5"/></svg>`,
  task: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 6h11M8 12h11M8 18h11"/><circle cx="4" cy="6" r="1"/><circle cx="4" cy="12" r="1"/><circle cx="4" cy="18" r="1"/></svg>`,
  gauge: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 17a8.5 8.5 0 1 1 15 0"/><path d="m12 13 4-4"/><circle cx="12" cy="13" r="1"/></svg>`,
  power: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M13 3 5 13.5h6L10 21l8-10.5h-6Z"/></svg>`,
  thermometer: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M10 13.5V5a2 2 0 1 1 4 0v8.5a4 4 0 1 1-4 0Z"/><path d="M12 9v6.5"/></svg>`,
  memory: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="7" width="16" height="10" rx="1.5"/><path d="M8 7v10m4-10v10m4-10v10M7 4v3m5-3v3m5-3v3M7 17v3m5-3v3m5-3v3"/></svg>`,
  chevron: `<svg class="chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>`,
  license: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 3h8l4 4v14H7z"/><path d="M15 3v5h5M10 12h6m-6 4h6"/></svg>`,
};

export function escapeHtml(value = "") {
  return String(value).replace(/[&<>'"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[char]);
}

export function branchName(ref = "") {
  return ref.replace(/^refs\/heads\//, "") || "detached";
}

export function shortSha(sha = "") {
  return sha.slice(0, 12);
}

export function profileLabel(run) {
  return variantLabel(run.metadata.build_profile_id);
}

// Variant IDs are lowercase identifiers such as w8a8_w16a16; readers see them in uppercase.
export function variantLabel(profile) {
  return String(profile).toUpperCase();
}

// Compile parameters keep the compiler's precision names; readers see the weight/activation widths.
const PRECISION_LABELS = { int8: "W8A8", bf16: "W16A16", a16w4: "W4A16", a16w8: "W8A16" };

export function precisionLabel(precision) {
  return PRECISION_LABELS[precision] || String(precision).toUpperCase();
}

// Every expandable area is the same card: a chevron that turns down when open, its name, a summary of
// what is inside (`meta`), and a "Show details" label that reads "Hide details" when open.
// Re-rendering keeps the rows the reader opened, by key.
export function disclosure(key, label, body, meta = "") {
  const open = state.openDisclosures.has(key);
  return `<details class="disclosure" data-disclosure="${escapeHtml(key)}"${open ? " open" : ""}><summary>${icons.chevron}<span class="disclosure-label">${escapeHtml(label)}</span>${meta ? `<span class="disclosure-meta">${escapeHtml(meta)}</span>` : ""}<span class="disclosure-action"><span class="disclosure-show">Show details</span><span class="disclosure-hide">Hide details</span></span></summary><div class="disclosure-body">${body}</div></details>`;
}

export function showToast(message, isError = false) {
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " error" : ""}`;
  toast.textContent = message;
  // A modal dialog covers the rest of the page, so the region moves into the open one. The download dialog
  // comes last in the document and opens above the Run the model dialog.
  const host = [...document.querySelectorAll("dialog[open]")].at(-1) || document.body;
  const region = elements["toast-region"];
  if (region.parentElement !== host) host.append(region);
  region.append(toast);
  setTimeout(() => toast.remove(), 5000);
}
