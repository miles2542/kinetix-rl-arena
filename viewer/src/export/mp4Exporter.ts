import { BufferTarget, CanvasSource, Mp4OutputFormat, Output } from 'mediabunny';
import type { KxrReplay } from '../replay/types';
import type { SpectatorEngine } from '../scene/SpectatorEngine';

export interface Mp4ExportOptions {
  fps?: number;
  bitrate?: number;
  signal?: AbortSignal;
  onProgress?: (ratio: number, frameIdx: number, totalFrames: number) => void;
}

export function isWebCodecsSupported(): boolean {
  return typeof window !== 'undefined' && typeof (window as unknown as { VideoEncoder?: unknown }).VideoEncoder === 'function';
}

/**
 * Deterministic fixed-timestep MP4 export via WebCodecs + Mediabunny.
 * Steps the 3D SpectatorEngine cleanly at `1 / fps` intervals independent of wall-clock FPS.
 */
export async function exportReplayToMp4(
  engine: SpectatorEngine,
  replay: KxrReplay,
  options: Mp4ExportOptions = {}
): Promise<Blob> {
  if (!isWebCodecsSupported()) {
    throw new Error('WebCodecs VideoEncoder is not available in this browser. Use Chromium/Edge/Chrome 94+.');
  }

  const fps = options.fps ?? 30;
  const bitrate = options.bitrate ?? 6_000_000;
  const durationSec = Math.max(0.5, replay.durationSec);
  const totalFrames = Math.max(1, Math.ceil(durationSec * fps));
  const frameDur = 1 / fps;

  const canvas = engine.getCanvas();
  const target = new BufferTarget();
  const output = new Output({
    format: new Mp4OutputFormat(),
    target,
  });

  const videoSource = new CanvasSource(canvas, {
    codec: 'avc',
    bitrate,
  });

  output.addVideoTrack(videoSource, { frameRate: fps });
  await output.start();

  const keyframeInterval = Math.max(1, Math.round(fps * 2));

  try {
    for (let i = 0; i < totalFrames; i++) {
      if (options.signal?.aborted) {
        await output.cancel();
        throw new Error('Export cancelled');
      }
      const t = Math.min(durationSec, i * frameDur);
      engine.renderAtTime(t, i === 0);
      await videoSource.add(t, frameDur, { keyFrame: i % keyframeInterval === 0 });
      options.onProgress?.((i + 1) / totalFrames, i + 1, totalFrames);

      // Yield briefly every 6 frames so progress UI stays responsive
      if (i % 6 === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    await output.finalize();
    if (!target.buffer) {
      throw new Error('MP4 muxer produced an empty buffer');
    }
    return new Blob([target.buffer], { type: 'video/mp4' });
  } catch (err) {
    try {
      await output.cancel();
    } catch {
      // ignore double-cancel
    }
    throw err;
  }
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
