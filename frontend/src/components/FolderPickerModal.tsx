import { useEffect, useState } from "react";
import { Folder, CornerLeftUp, X } from "lucide-react";

interface FsListing {
  current: string;
  parent: string | null;
  dirs: string[];
}

interface Props {
  initialPath?: string;
  onSelect: (path: string) => void;
  onClose: () => void;
}

export function FolderPickerModal({ initialPath, onSelect, onClose }: Props) {
  const [listing, setListing] = useState<FsListing | null>(null);
  const [err, setErr] = useState<string | null>(null);

  async function browse(path?: string) {
    setErr(null);
    const query = path ? `?path=${encodeURIComponent(path)}` : "";
    const res = await fetch(`/api/fs${query}`);
    if (!res.ok) {
      const body = (await res.json()) as { detail?: string };
      setErr(body.detail ?? "Failed to open folder");
      return;
    }
    setListing((await res.json()) as FsListing);
  }

  useEffect(() => {
    browse(initialPath);
  }, [initialPath]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Choose Workspace Folder"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-xs p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg rounded-xl border border-zinc-800 bg-zinc-900 p-4 shadow-2xl space-y-3"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-zinc-100">Choose Workspace Folder</h2>
          <button
            type="button"
            aria-label="Close"
            onClick={onClose}
            className="rounded-md p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {err && (
          <div className="rounded-lg border border-red-500/40 bg-red-950/40 px-3 py-2 text-xs text-red-300">
            {err}
          </div>
        )}

        {listing && (
          <>
            <div className="rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs font-mono text-zinc-300 break-all">
              {listing.current}
            </div>
            <div className="max-h-64 overflow-y-auto space-y-1 pr-1">
              {listing.parent && (
                <button
                  type="button"
                  onClick={() => browse(listing.parent!)}
                  className="flex w-full items-center gap-2 rounded-lg bg-zinc-950/60 px-3 py-2 text-left text-xs text-zinc-300 hover:bg-zinc-800 transition"
                >
                  <CornerLeftUp className="h-3.5 w-3.5 text-zinc-400" />
                  <span>.. (Parent Folder)</span>
                </button>
              )}
              {listing.dirs.map((dir) => (
                <button
                  key={dir}
                  type="button"
                  onClick={() => browse(`${listing.current}/${dir}`)}
                  className="flex w-full items-center gap-2 rounded-lg bg-zinc-950/60 px-3 py-2 text-left text-xs text-zinc-200 hover:bg-zinc-800 transition"
                >
                  <Folder className="h-3.5 w-3.5 text-blue-400 shrink-0" />
                  <span className="truncate">{dir}</span>
                </button>
              ))}
              {listing.dirs.length === 0 && (
                <div className="px-3 py-4 text-center text-xs text-zinc-500">
                  No subfolders
                </div>
              )}
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-zinc-700 px-3 py-1.5 text-xs font-medium text-zinc-300 hover:bg-zinc-800 transition"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => onSelect(listing.current)}
                className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500 transition"
              >
                Use This Folder
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
