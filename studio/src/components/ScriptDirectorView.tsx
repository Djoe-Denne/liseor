import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  Box,
  FormControl,
  InputAdornment,
  InputLabel,
  MenuItem,
  Pagination,
  Paper,
  Select,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import SearchIcon from '@mui/icons-material/Search';
import { audioSliceUrl } from '../api/client';
import type {
  BookCastBible,
  ChapterDag,
  DeliveryNode,
  NodeReviewPatch,
  ReadingStyle,
} from '../types/liseor';
import { NodeRowCard } from './NodeRowCard';

interface ScriptDirectorViewProps {
  dag: ChapterDag | null;
  castBible: BookCastBible | null;
  hasAudio: boolean;
  auditionAvailable: boolean;
  style: ReadingStyle;
  onSaveNode: (patch: NodeReviewPatch) => Promise<void>;
  onAuditionComplete: () => void;
}

type NodeFilterMode = 'all' | 'dialogue' | 'review' | 'emphasized';

const PAGE_SIZE = 30;

export const ScriptDirectorView: React.FC<ScriptDirectorViewProps> = ({
  dag,
  castBible,
  hasAudio,
  auditionAvailable,
  style,
  onSaveNode,
  onAuditionComplete,
}) => {
  const [filterMode, setFilterMode] = useState<NodeFilterMode>('all');
  const [speakerFilter, setSpeakerFilter] = useState<string>('__all__');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [playingNodeId, setPlayingNodeId] = useState<number | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
    };
  }, []);

  const speakerChoices = useMemo(() => {
    const map = new Map<string, string>();
    map.set('narrator', 'Narrator (narrator)');
    map.set('unknown', 'Unknown (unknown)');
    for (const c of castBible?.characters ?? []) {
      map.set(c.character_id, `${c.canonical_name} (${c.character_id})`);
    }
    for (const n of dag?.nodes ?? []) {
      if (!map.has(n.speaker_id)) {
        map.set(n.speaker_id, n.speaker_id);
      }
    }
    return Array.from(map.entries()).map(([id, label]) => ({ id, label }));
  }, [castBible, dag]);

  const filteredNodes = useMemo(() => {
    if (!dag) return [];
    const q = search.trim().toLowerCase();
    return dag.nodes.filter((n) => {
      if (filterMode === 'dialogue' && n.segment_kind !== 'dialogue') return false;
      if (filterMode === 'review' && !n.needs_llm_escalation) return false;
      if (filterMode === 'emphasized' && (n.word_emphases?.length ?? 0) === 0) return false;
      if (speakerFilter !== '__all__' && n.speaker_id !== speakerFilter) return false;
      if (q) {
        const matchFr = n.fr_text.toLowerCase().includes(q);
        const matchEn = n.en_text.toLowerCase().includes(q);
        const matchSpk = n.speaker_id.toLowerCase().includes(q);
        if (!matchFr && !matchEn && !matchSpk) return false;
      }
      return true;
    });
  }, [dag, filterMode, speakerFilter, search]);

  useEffect(() => {
    setPage(1);
  }, [filterMode, speakerFilter, search]);

  const pageCount = Math.max(1, Math.ceil(filteredNodes.length / PAGE_SIZE));
  const pagedNodes = useMemo(() => {
    const start = (page - 1) * PAGE_SIZE;
    return filteredNodes.slice(start, start + PAGE_SIZE);
  }, [filteredNodes, page]);

  const handlePlayToggle = (node: DeliveryNode) => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }
    if (playingNodeId === node.node_id || !node.prosody) {
      setPlayingNodeId(null);
      return;
    }
    const audio = new Audio(audioSliceUrl(node.prosody.start_ms, node.prosody.end_ms));
    audioRef.current = audio;
    setPlayingNodeId(node.node_id);
    audio.onended = () => setPlayingNodeId(null);
    audio.onerror = () => setPlayingNodeId(null);
    void audio.play();
  };

  if (!dag) {
    return (
      <Alert severity="info" variant="outlined">
        No Chapter DAG JSON was passed to <code>liseor studio</code>. Pass{' '}
        <code>--dag-json path/to/dag.json</code> to direct per-segment acting.
      </Alert>
    );
  }

  return (
    <Stack spacing={2}>
      {/* Filter toolbar */}
      <Paper sx={{ p: 1.5 }}>
        <Stack direction="row" spacing={1.5} flexWrap="wrap" useFlexGap alignItems="center">
          <ToggleButtonGroup
            size="small"
            exclusive
            value={filterMode}
            onChange={(_, v) => {
              if (v) setFilterMode(v as NodeFilterMode);
            }}
          >
            <ToggleButton value="all">All ({dag.nodes.length})</ToggleButton>
            <ToggleButton value="dialogue">
              Dialogues ({dag.stats.dialogue_nodes})
            </ToggleButton>
            <ToggleButton value="review">
              Needs Review ({dag.stats.llm_escalation_count})
            </ToggleButton>
            <ToggleButton value="emphasized">
              Emphasized ({dag.nodes.filter((n) => (n.word_emphases?.length ?? 0) > 0).length})
            </ToggleButton>
          </ToggleButtonGroup>

          <FormControl size="small" sx={{ minWidth: 190 }}>
            <InputLabel>Speaker Filter</InputLabel>
            <Select
              label="Speaker Filter"
              value={speakerFilter}
              onChange={(e) => setSpeakerFilter(e.target.value)}
            >
              <MenuItem value="__all__">All Speakers</MenuItem>
              {speakerChoices.map((s) => (
                <MenuItem key={s.id} value={s.id}>
                  {s.label}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <TextField
            placeholder="Search FR / EN text…"
            sx={{ minWidth: 230, flexGrow: 1 }}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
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

          <Typography variant="caption" color="text.secondary">
            Showing {filteredNodes.length} node(s)
          </Typography>
        </Stack>
      </Paper>

      {/* Node list */}
      <Stack spacing={1.25}>
        {pagedNodes.map((node) => (
          <NodeRowCard
            key={node.node_id}
            node={node}
            speakerChoices={speakerChoices}
            hasAudio={hasAudio}
            auditionAvailable={auditionAvailable}
            style={style}
            isPlaying={playingNodeId === node.node_id}
            onPlayToggle={handlePlayToggle}
            onSave={onSaveNode}
            onAuditionComplete={onAuditionComplete}
          />
        ))}
        {pagedNodes.length === 0 && (
          <Paper sx={{ p: 4, textAlign: 'center' }}>
            <Typography color="text.secondary">No nodes match the current filter.</Typography>
          </Paper>
        )}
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
