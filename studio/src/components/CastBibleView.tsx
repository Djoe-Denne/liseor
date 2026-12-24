import React, { useMemo, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  InputAdornment,
  List,
  ListItemButton,
  ListItemText,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import AddIcon from '@mui/icons-material/Add';
import MergeTypeIcon from '@mui/icons-material/MergeType';
import SearchIcon from '@mui/icons-material/Search';
import type {
  BookCastBible,
  ChapterDag,
  CharacterSheet,
  ReadingStyle,
  VocalSheet,
} from '../types/liseor';
import { CharacterEditor } from './CharacterEditor';
import { MergeDialog } from './MergeDialog';

interface CastBibleViewProps {
  castBible: BookCastBible | null;
  dag: ChapterDag | null;
  chapterIndex: number;
  hasAudio: boolean;
  auditionAvailable: boolean;
  style: ReadingStyle;
  busy: boolean;
  onUpdateCharacter: (character: CharacterSheet, vocal: VocalSheet) => Promise<void>;
  onCreateCharacter: (character: CharacterSheet, vocal: VocalSheet) => Promise<void>;
  onDeleteCharacter: (characterId: string) => Promise<void>;
  onMergeCharacters: (sourceIds: string[], targetId: string) => Promise<void>;
  onAuditionComplete: () => void;
}

function defaultVocalSheet(characterId: string): VocalSheet {
  return {
    character_id: characterId,
    placement: 'neutral',
    grain: 'clean',
    cadence: 'measured',
    attitude: 'measured_neutral',
    lora_archetype_tag: 'neutral_dialogue',
    acting_cue: 'Natural, grounded delivery.',
    pitch_shift_override_st: null,
    pace_scale_override: null,
    rms_offset_override_db: null,
    anchor_bias: null,
    custom_anchor_wav: null,
    custom_anchor_text: null,
    reviewed_by: 'human',
  };
}

export const CastBibleView: React.FC<CastBibleViewProps> = ({
  castBible,
  dag,
  chapterIndex,
  hasAudio,
  auditionAvailable,
  style,
  busy,
  onUpdateCharacter,
  onCreateCharacter,
  onDeleteCharacter,
  onMergeCharacters,
  onAuditionComplete,
}) => {
  const [search, setSearch] = useState('');
  const [selectedId, setSelectedId] = useState<string>('');
  const [mergeOpen, setMergeOpen] = useState(false);
  const [newOpen, setNewOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [newRole, setNewRole] = useState('');

  const characters = castBible?.characters ?? [];
  const vocalMap = useMemo(() => {
    const map = new Map<string, VocalSheet>();
    for (const v of castBible?.vocal_sheets ?? []) {
      map.set(v.character_id, v);
    }
    return map;
  }, [castBible]);

  const nodeCounts = useMemo(() => {
    const map = new Map<string, number>();
    if (dag) {
      for (const n of dag.nodes) {
        map.set(n.speaker_id, (map.get(n.speaker_id) ?? 0) + 1);
      }
    }
    return map;
  }, [dag]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return [...characters]
      .filter((c) => {
        if (!q) return true;
        return (
          c.canonical_name.toLowerCase().includes(q) ||
          c.character_id.toLowerCase().includes(q) ||
          (c.social_role ?? '').toLowerCase().includes(q) ||
          (c.aliases ?? []).some((a) => a.toLowerCase().includes(q))
        );
      })
      .sort((a, b) => {
        const diff = (nodeCounts.get(b.character_id) ?? 0) - (nodeCounts.get(a.character_id) ?? 0);
        if (diff !== 0) return diff;
        return a.canonical_name.localeCompare(b.canonical_name);
      });
  }, [characters, search, nodeCounts]);

  const activeChar = useMemo(() => {
    if (characters.length === 0) return null;
    return characters.find((c) => c.character_id === selectedId) ?? filtered[0] ?? characters[0];
  }, [characters, filtered, selectedId]);

  const activeDialogueNodes = useMemo(() => {
    if (!dag || !activeChar) return [];
    const own = dag.nodes.filter(
      (n) =>
        n.speaker_id === activeChar.character_id &&
        (n.segment_kind === 'dialogue' || n.segment_kind === 'internal_monologue'),
    );
    if (own.length > 0) return own;
    return dag.nodes.filter((n) => n.segment_kind === 'dialogue').slice(0, 15);
  }, [dag, activeChar]);

  if (!castBible) {
    return (
      <Alert severity="info" variant="outlined">
        No CastBible JSON was passed to <code>liseor studio</code>. Pass{' '}
        <code>--cast-bible path/to/cast_vocal_sheets.json</code> to edit character sheets.
      </Alert>
    );
  }

  const handleCreate = async () => {
    const canonical = newName.trim();
    if (!canonical) return;
    const slug = canonical
      .toLowerCase()
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_|_$/g, '');
    const cid = slug || `character_${characters.length + 1}`;
    const newChar: CharacterSheet = {
      character_id: cid,
      canonical_name: canonical,
      aliases: [],
      social_role: newRole.trim() || null,
      social_posture: 'neutral',
      anatomy: {
        gender: 'unknown',
        age_band: 'adult',
        accent_or_sociolect: null,
        physical_speech_traits: [],
        evidence_quotes: [],
        apply_to_internal_monologue: false,
      },
      temperament: {
        primary: 'neutral',
        secondary_traits: [],
      },
      arc_modifiers: [],
    };
    const vocal = defaultVocalSheet(cid);
    await onCreateCharacter(newChar, vocal);
    setSelectedId(cid);
    setNewOpen(false);
    setNewName('');
    setNewRole('');
  };

  return (
    <Box
      sx={{
        display: 'grid',
        gridTemplateColumns: { xs: '1fr', md: '300px 1fr' },
        gap: 2,
        alignItems: 'start',
      }}
    >
      {/* Left rail: character list */}
      <Paper sx={{ p: 1.5, position: { md: 'sticky' }, top: 68 }}>
        <Stack spacing={1.25}>
          <TextField
            placeholder="Filter cast or alias…"
            fullWidth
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

          <Stack direction="row" spacing={1}>
            <Button
              fullWidth
              variant="outlined"
              startIcon={<AddIcon fontSize="small" />}
              onClick={() => setNewOpen(true)}
              disabled={busy}
            >
              New
            </Button>
            <Button
              fullWidth
              variant="outlined"
              color="secondary"
              startIcon={<MergeTypeIcon fontSize="small" />}
              onClick={() => setMergeOpen(true)}
              disabled={busy || characters.length < 2}
            >
              Merge
            </Button>
          </Stack>

          <List
            dense
            sx={{
              maxHeight: 'calc(100vh - 230px)',
              overflowY: 'auto',
              p: 0,
            }}
          >
            {filtered.map((c) => {
              const count = nodeCounts.get(c.character_id) ?? 0;
              const v = vocalMap.get(c.character_id);
              const selected = activeChar?.character_id === c.character_id;
              return (
                <ListItemButton
                  key={c.character_id}
                  selected={selected}
                  onClick={() => setSelectedId(c.character_id)}
                  sx={{
                    borderRadius: 1,
                    mb: 0.5,
                    border: selected ? '1px solid #e5a044' : '1px solid transparent',
                  }}
                >
                  <ListItemText
                    primary={
                      <Stack direction="row" justifyContent="space-between" alignItems="center">
                        <Typography
                          variant="body2"
                          sx={{ fontWeight: selected ? 600 : 500 }}
                          noWrap
                        >
                          {c.canonical_name}
                        </Typography>
                        <Chip
                          label={count}
                          size="small"
                          sx={{
                            height: 18,
                            fontSize: 11,
                            bgcolor: count > 0 ? '#242c3b' : '#181c24',
                          }}
                        />
                      </Stack>
                    }
                    secondary={
                      <Stack
                        direction="row"
                        spacing={0.5}
                        alignItems="center"
                        sx={{ mt: 0.25 }}
                        flexWrap="wrap"
                      >
                        <Typography variant="caption" color="text.secondary" noWrap>
                          {c.social_posture && c.social_posture !== 'neutral'
                            ? c.social_posture
                            : c.temperament.primary}
                        </Typography>
                        {v?.reviewed_by && (
                          <Chip
                            label={v.reviewed_by}
                            size="small"
                            color={v.reviewed_by === 'human' ? 'primary' : 'default'}
                            variant="outlined"
                            sx={{ height: 16, fontSize: 10 }}
                          />
                        )}
                      </Stack>
                    }
                  />
                </ListItemButton>
              );
            })}
          </List>
        </Stack>
      </Paper>

      {/* Right detail: character editor */}
      <Box>
        {activeChar ? (
          <CharacterEditor
            character={activeChar}
            vocal={vocalMap.get(activeChar.character_id) ?? defaultVocalSheet(activeChar.character_id)}
            chapterIndex={chapterIndex}
            nodeCount={nodeCounts.get(activeChar.character_id) ?? 0}
            dialogueNodes={activeDialogueNodes}
            hasAudio={hasAudio}
            auditionAvailable={auditionAvailable}
            style={style}
            saving={busy}
            onSave={onUpdateCharacter}
            onDelete={async (cid) => {
              await onDeleteCharacter(cid);
              setSelectedId('');
            }}
            onAuditionComplete={onAuditionComplete}
          />
        ) : (
          <Paper sx={{ p: 4, textAlign: 'center' }}>
            <Typography color="text.secondary">
              No characters yet. Click <strong>New</strong> to add one.
            </Typography>
          </Paper>
        )}
      </Box>

      {/* Merge duplicate characters dialog */}
      <MergeDialog
        open={mergeOpen}
        characters={characters}
        dag={dag}
        initialTargetId={activeChar?.character_id}
        onClose={() => setMergeOpen(false)}
        onConfirm={onMergeCharacters}
      />

      {/* Create character dialog */}
      <Dialog open={newOpen} onClose={() => setNewOpen(false)} maxWidth="xs" fullWidth>
        <DialogTitle>New Character Sheet</DialogTitle>
        <DialogContent>
          <Stack spacing={2} sx={{ mt: 1 }}>
            <TextField
              label="Canonical Name"
              autoFocus
              fullWidth
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
            />
            <TextField
              label="Social Role (optional)"
              fullWidth
              placeholder="e.g. commander, apprentice"
              value={newRole}
              onChange={(e) => setNewRole(e.target.value)}
            />
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setNewOpen(false)} color="inherit">
            Cancel
          </Button>
          <Button variant="contained" onClick={handleCreate} disabled={!newName.trim() || busy}>
            Create
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  );
};
