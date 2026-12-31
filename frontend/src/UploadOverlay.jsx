import React from "react";
import { Loader2, Upload } from "lucide-react";

export function UploadOverlay({ state }) {
  if (!state) return null;
  const isUploading = state.phase === "uploading";
  const pct = Math.max(0, Math.min(100, Number(state.percent) || 0));

  return (
    <div className="upload-overlay" role="status" aria-live="polite">
      <div className="upload-card">
        <div className="upload-icon-wrap">
          {isUploading ? (
            <Upload className="upload-icon" />
          ) : (
            <Loader2 className="upload-spin" />
          )}
        </div>
        <h4>
          {isUploading
            ? "Uploading video..."
            : state.text || "Upload complete. Preparing video..."}
        </h4>
        {isUploading ? (
          <>
            <div className="upload-pct">{pct}%</div>
            <div
              className="upload-bar"
              role="progressbar"
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div className="upload-bar-fill" style={{ width: `${pct}%` }} />
            </div>
          </>
        ) : (
          <small>Initializing session and detection pipeline</small>
        )}
      </div>
    </div>
  );
}
