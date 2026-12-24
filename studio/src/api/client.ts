import type {
  AuditionRequest,
  AuditionResult,
  BookCastBible,
  ChapterDag,
  CharacterSheet,
  DagCoverageStats,
  DeliveryNode,
  MergeSummary,
  NodeReviewPatch,
  ReadingStyle,
  SessionSnapshot,
  SingleNarratorBlock,
  VocalSheet,
} from '../types/liseor';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { error?: string };
      if (errBody.error) detail = errBody.error;
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchSession(style?: ReadingStyle): Promise<SessionSnapshot> {
  const q = style ? `?style=${encodeURIComponent(style)}` : '';
  return requestJson<SessionSnapshot>(`/api/session${q}`);
}

export async function fetchBlocksPreview(
  style: ReadingStyle,
): Promise<{ style: ReadingStyle; blocks: SingleNarratorBlock[] }> {
  return requestJson(`/api/blocks/preview?style=${encodeURIComponent(style)}`);
}

export async function updateCharacter(
  character: CharacterSheet,
  vocal: VocalSheet | null,
): Promise<{ cast_bible: BookCastBible; blocks_preview: SingleNarratorBlock[] }> {
  return requestJson(`/api/cast/character/${encodeURIComponent(character.character_id)}`, {
    method: 'PUT',
    body: JSON.stringify({ character, vocal }),
  });
}

export async function createCharacter(
  character: CharacterSheet,
  vocal: VocalSheet | null,
): Promise<{ cast_bible: BookCastBible; blocks_preview: SingleNarratorBlock[] }> {
  return requestJson('/api/cast/character', {
    method: 'POST',
    body: JSON.stringify({ character, vocal }),
  });
}

export async function deleteCharacter(
  characterId: string,
): Promise<{ cast_bible: BookCastBible; blocks_preview: SingleNarratorBlock[] }> {
  return requestJson(`/api/cast/character/${encodeURIComponent(characterId)}`, {
    method: 'DELETE',
  });
}

export async function mergeCharacters(
  sourceIds: string[],
  targetId: string,
): Promise<{
  summary: MergeSummary;
  cast_bible: BookCastBible;
  dag: ChapterDag | null;
  blocks_preview: SingleNarratorBlock[];
}> {
  return requestJson('/api/cast/merge', {
    method: 'POST',
    body: JSON.stringify({ source_ids: sourceIds, target_id: targetId }),
  });
}

export async function patchDagNode(
  patch: NodeReviewPatch,
): Promise<{
  node: DeliveryNode;
  stats: DagCoverageStats;
  blocks_preview: SingleNarratorBlock[];
}> {
  return requestJson(`/api/dag/node/${patch.node_id}`, {
    method: 'PUT',
    body: JSON.stringify(patch),
  });
}

export async function exportReviewPatch(): Promise<unknown> {
  return requestJson('/api/export-patch');
}

export function audioSliceUrl(startMs: number, endMs: number): string {
  return `/api/audio/slice?start_ms=${Math.max(0, Math.round(startMs))}&end_ms=${Math.max(100, Math.round(endMs))}`;
}

export async function runAudition(req: AuditionRequest): Promise<AuditionResult> {
  const res = await fetch('/api/audition', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { error?: string };
      if (errBody.error) detail = errBody.error;
    } catch {
      // keep HTTP status fallback
    }
    throw new Error(detail);
  }
  const blob = await res.blob();
  const blobUrl = URL.createObjectURL(blob);
  const numHeader = (name: string, fallback = 0): number => {
    const raw = res.headers.get(name);
    const parsed = raw != null ? Number(raw) : NaN;
    return Number.isFinite(parsed) ? parsed : fallback;
  };
  return {
    blobUrl,
    durationSecs: numHeader('X-Liseor-Duration-Secs'),
    wallMs: numHeader('X-Liseor-Wall-Ms'),
    rtf: numHeader('X-Liseor-Rtf'),
    attempts: numHeader('X-Liseor-Attempts', 1),
    pitchSt: numHeader('X-Liseor-Pitch-St'),
    pace: numHeader('X-Liseor-Pace', 1),
    emotion: res.headers.get('X-Liseor-Emotion') ?? 'neutral',
    targetRmsDb: numHeader('X-Liseor-Target-Rms', -20),
    speakerId: res.headers.get('X-Liseor-Speaker') ?? 'narrator',
    usedCustomAnchor: res.headers.get('X-Liseor-Custom-Anchor') === 'true',
  };
}

export async function unloadAuditionGpu(): Promise<{ audition_loaded: boolean }> {
  return requestJson('/api/audition/unload', { method: 'POST' });
}
