import React, { useMemo, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  InputAdornment,
  Pagination,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import RecordVoiceOverIcon from '@mui/icons-material/RecordVoiceOver';
import SearchIcon from '@mui/icons-material/Search';
import { runAudition } from '../api/client';
import type { AuditionResult, ReadingStyle, SingleNarratorBlock } from '../types/liseor';

interface BlocksPreviewViewProps {
  blocks: SingleNarratorBlock[];
  style: ReadingStyle;
  auditionAvailable: boolean;
  onAuditionComplete: () => void;
}

const PAGE_SIZE = 30;

export const BlocksPreviewView: React.FC<BlocksPreviewViewProps> = ({
  blocks,
  style,
  auditionAvailable,
  onAuditionComplete,
}) => {
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [auditioningId, setAuditioningId] = useState<number | null>(null);
  const [auditionMap, setAuditionMap] = useState<Record<number, AuditionResult>>({});
  const [auditionErr, setAuditionErr] = useState<string | null>(null);

  const handleAuditionBlock = async (blockId: number) => {
    setAuditioningId(blockId);
    setAuditionErr(null);
    try {
      const res = await runAudition({ block_id: blockId, style });
      setAuditionMap((prev) => {
        if (prev[blockId]) URL.revokeObjectURL(prev[blockId].blobUrl);
        return { ...prev, [blockId]: res };
      });
      onAuditionComplete();
    } catch (err) {
      setAuditionErr(err instanceof Error ? err.message : String(err));
    } finally {
      setAuditioningId(null);
    }
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return blocks;
    return blocks.filter(
      (b) =>
        b.text.toLowerCase().includes(q) ||
        (b.primary_character_id ?? '').toLowerCase().includes(q) ||
        b.emotion.toLowerCase().includes(q) ||
        (b.character_vocal_cue ?? '').toLowerCase().includes(q),
    );
  }, [blocks, search]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const paged = useMemo(() => {
    const start = (page - 1) * PAGE_SIZE;
    return filtered.slice(start, start + PAGE_SIZE);
  }, [filtered, page]);

  if (blocks.length === 0) {
    return (
      <Alert severity="info" variant="outlined">
        No compiled synthesis blocks available. Load a Chapter DAG to preview fused synthesis
        blocks in real time.
      </Alert>
    );
  }

  return (
    <Stack spacing={2}>
      <Paper sx={{ p: 1.5 }}>
        <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap">
          <Typography variant="body2" color="text.secondary">
            Live compiled blocks for reading style <strong>{style}</strong> — updates instantly
            whenever you save a Cast Bible character or Chapter DAG node.
          </Typography>
          <Box sx={{ flexGrow: 1 }} />
          <TextField
            placeholder="Filter by text, speaker, emotion…"
            sx={{ minWidth: 300 }}
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            slotProps={{
              input: {
                startAdornment: (
                  <InputAdornment position="start">
                    <SearchIcon fontSize="small" color="action" />
                  </InputAdornment>
                ),
              },
            }}
          />
        </Stack>
      </Paper>

      {auditionErr && (
        <Alert severity="error" variant="outlined" onClose={() => setAuditionErr(null)}>
          {auditionErr}
        </Alert>
      )}

      <Stack spacing={1.25}>
        {paged.map((b) => {
          const effPace = b.icl_pace_multiplier * b.character_pace_scale;
          const aud = auditionMap[b.block_id];
          const isSynth = auditioningId === b.block_id;
          return (
            <Paper key={b.block_id} sx={{ p: 1.5 }}>
              <Stack
                direction="row"
                spacing={0.75}
                alignItems="center"
                flexWrap="wrap"
                useFlexGap
                sx={{ mb: 1 }}
              >
                <Chip
                  label={`B${String(b.block_id).padStart(2, '0')}`}
                  size="small"
                  sx={{ fontFamily: 'monospace', bgcolor: '#1d2330', height: 22 }}
                />
                <Chip
                  label={b.primary_character_id ?? 'narrator'}
                  size="small"
                  color={b.primary_character_id ? 'primary' : 'default'}
                  variant={b.primary_character_id ? 'outlined' : 'filled'}
                  sx={{ height: 22 }}
                />
                <Chip label={b.emotion} size="small" color="secondary" variant="outlined" sx={{ height: 22 }} />
                <Chip
                  label={`pitch ${b.character_pitch_shift_st >= 0 ? '+' : ''}${b.character_pitch_shift_st.toFixed(1)}st`}
                  size="small"
                  sx={{ fontFamily: 'monospace', height: 22, bgcolor: '#181d27' }}
                />
                <Chip
                  label={`pace ${effPace.toFixed(2)}x`}
                  size="small"
                  sx={{ fontFamily: 'monospace', height: 22, bgcolor: '#181d27' }}
                />
                <Chip
                  label={`RMS ${b.target_rms_db.toFixed(1)} dB`}
                  size="small"
                  sx={{ fontFamily: 'monospace', height: 22, bgcolor: '#181d27' }}
                />
                <Chip
                  label={`pre ${b.pause_before_ms}ms`}
                  size="small"
                  sx={{ fontFamily: 'monospace', height: 22, bgcolor: '#181d27' }}
                />
                {(b.word_emphases ?? []).map((em, i) => (
                  <Chip
                    key={`${em.fr_word}-${i}`}
                    label={`★ ${em.fr_word} +${em.target_vowel_stretch_ms}ms`}
                    size="small"
                    color="primary"
                    sx={{ height: 22 }}
                  />
                ))}
                <Box sx={{ flexGrow: 1 }} />
                {auditionAvailable && (
                  <Button
                    size="small"
                    variant="outlined"
                    color="primary"
                    startIcon={
                      isSynth ? (
                        <CircularProgress size={13} color="inherit" />
                      ) : (
                        <RecordVoiceOverIcon fontSize="small" />
                      )
                    }
                    disabled={auditioningId !== null}
                    onClick={() => void handleAuditionBlock(b.block_id)}
                  >
                    {isSynth ? 'Synthesizing…' : 'Audition Block'}
                  </Button>
                )}
              </Stack>

              <Typography variant="body2" sx={{ lineHeight: 1.5, mb: b.character_vocal_cue ? 0.75 : 0 }}>
                {b.text}
              </Typography>

              {b.character_vocal_cue && (
                <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                  Vocal cue: {b.character_vocal_cue}
                </Typography>
              )}

              {aud && (
                <Stack
                  direction={{ xs: 'column', sm: 'row' }}
                  spacing={1}
                  alignItems={{ xs: 'stretch', sm: 'center' }}
                  sx={{ mt: 1.25, pt: 1, borderTop: '1px dashed #252b37' }}
                >
                  <audio
                    key={aud.blobUrl}
                    controls
                    autoPlay
                    src={aud.blobUrl}
                    style={{ height: 32, flexGrow: 1 }}
                  />
                  <Chip
                    label={`${aud.durationSecs.toFixed(1)}s · gen ${(aud.wallMs / 1000).toFixed(1)}s · RTF ${aud.rtf.toFixed(2)}`}
                    size="small"
                    color="primary"
                    variant="outlined"
                    sx={{ fontFamily: 'monospace', height: 22 }}
                  />
                </Stack>
              )}
            </Paper>
          );
        })}
      </Stack>

      {pageCount > 1 && (
        <Box sx={{ display: 'flex', justifyContent: 'center', py: 1 }}>
          <Pagination
            count={pageCount}
            page={page}
            onChange={(_, p) => setPage(p)}
            color="primary"
            size="small"
          />
        </Box>
      )}
    </Stack>
  );
};
