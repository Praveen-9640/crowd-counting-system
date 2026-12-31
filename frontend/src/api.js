export const base = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");
export async function api(path, body) {
  const res = await fetch(
    base + "/api/" + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await res.json();
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  return data;
}
export function upload(file, progress, session) {
  return new Promise((resolve, reject) => {
    const req = (session.req = new XMLHttpRequest());
    req.open("POST", base + "/api/video/upload");
    req.responseType = "json";
    req.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((100 * e.loaded) / e.total);
        progress("Uploading " + pct + "%", pct);
      }
    };
    req.upload.onload = () =>
      progress("Upload complete. Preparing video...", 100);
    req.onerror = req.onabort = () => reject(Error("Upload interrupted"));
    req.onload = () =>
      req.status === 201
        ? resolve(req.response)
        : reject(Error(req.response?.detail || "Upload failed"));
    const data = new FormData();
    data.append("file", file);
    req.send(data);
  });
}
