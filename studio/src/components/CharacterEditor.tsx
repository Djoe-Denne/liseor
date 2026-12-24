import React, { useEffect, useRef, useState } from 'react';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Divider,
  FormControl,
  FormControlLabel,
  Grid,
  IconButton,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Slider,
  Stack,
  Switch,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import AddIcon from '@mui/icons-material/Add';
import CasinoIcon from '@mui/icons-material/Casino';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import PlayArrowIcon from '@mui/icons-material/PlayArrow';
import RecordVoiceOverIcon from '@mui/icons-material/RecordVoiceOver';
import RestartAltIcon from '@mui/icons-material/RestartAlt';
import SaveIcon from '@mui/icons-material/Save';
import StopIcon from '@mui/icons-material/Stop';
import { audioSliceUrl, runAudition } from '../api/client';
import type {
  AgeBand,
  ArcModifier,
  AuditionResult,
  BaseCadence,
  CharacterGender,
  CharacterSheet,
  DeliveryNode,
  DictionAttitude,
  EmotionBucket,
  ReadingStyle,
  SocialPosture,
  TemperamentKind,
  VocalGrain,
  VocalPlacement,
  VocalSheet,
} from '../types/liseor';
import {
  EMOTION_OPTIONS,
  SOCIAL_POSTURE_OPTIONS,
  TEMPERAMENT_OPTIONS,
} from '../types/liseor';

interface CharacterEditorProps {
  character: CharacterSheet;
  vocal: VocalSheet;
  chapterIndex: number;
  nodeCount: number;
  dialogueNodes: DeliveryNode[];
  hasAudio: boolean;
  auditionAvailable: boolean;
  style: ReadingStyle;
  saving: boolean;
  onSave: (character: CharacterSheet, vocal: VocalSheet) => Promise<void>;
  onDelete: (characterId: string) => Promise<void>;
  onAuditionComplete: () => void;
}

const GENDER_OPTIONS: CharacterGender[] = ['unknown', 'male', 'female', 'neutral_posthuman'];
const AGE_OPTIONS: AgeBand[] = [
  'unknown',
  'child',
  'young_adult',
  'adult',
  'middle_aged',
  'elderly',
  'ageless',
];
const PLACEMENT_OPTIONS: VocalPlacement[] = ['chest_deep', 'neutral', 'light_soft'];
const GRAIN_OPTIONS: VocalGrain[] = [
  'clean',
  'gravelly',
  'dry_clipped',
  'soft_breathy',
  'impaired_articulation',
];
const CADENCE_OPTIONS: BaseCadence[] = ['unhurried', 'measured', 'brisk'];
const ATTITUDE_OPTIONS: DictionAttitude[] = [
  'measured_neutral',
  'academic_precise',
  'colloquial_blunt',
  'warm_gentle',
  'deadpan_ironic',
  'sharp_biting',
];

function cloneSheet<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T;
}

export const CharacterEditor: React.FC<CharacterEditorProps> = ({
  character,
  vocal,
  chapterIndex,
  nodeCount,
  dialogueNodes,
  hasAudio,
  auditionAvailable,
  style,
  saving,
  onSave,
  onDelete,
  onAuditionComplete,
}) => {
  const [draftChar, setDraftChar] = useState<CharacterSheet>(() => cloneSheet(character));
  const [draftVocal, setDraftVocal] = useState<VocalSheet>(() => cloneSheet(vocal));
  const [dirty, setDirty] = useState(false);

  const [newAlias, setNewAlias] = useState('');
  const [newTrait, setNewTrait] = useState('');
  const [newSecondaryTrait, setNewSecondaryTrait] = useState('');

  // Live voice audition state (uses unsaved draftChar + draftVocal so directors can tune by ear)
  const [selectedLineId, setSelectedLineId] = useState<string>(
    dialogueNodes[0] ? String(dialogueNodes[0].node_id) : '__custom__',
  );
  const [auditionText, setAuditionText] = useState<string>(
    dialogueNodes[0]?.fr_text ?? "Eh bien, qu'avez-vous à répondre ?",
  );
  const [auditionEmotion, setAuditionEmotion] = useState<EmotionBucket | ''>('');
  const [auditioning, setAuditioning] = useState(false);
  const [auditionError, setAuditionError] = useState<string | null>(null);
  const [auditionResult, setAuditionResult] = useState<AuditionResult | null>(null);
  const [auditionSeed, setAuditionSeed] = useState<number>(101);
  const [playingRef, setPlayingRef] = useState(false);
  const refAudioEl = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    setDraftChar(cloneSheet(character));
    setDraftVocal(cloneSheet(vocal));
    setDirty(false);
    setNewAlias('');
    setNewTrait('');
    setNewSecondaryTrait('');
    const first = dialogueNodes[0];
    setSelectedLineId(first ? String(first.node_id) : '__custom__');
    setAuditionText(first?.fr_text ?? "Eh bien, qu'avez-vous à répondre ?");
    setAuditionEmotion('');
    setAuditionError(null);
    setAuditionResult((prev) => {
      if (prev) URL.revokeObjectURL(prev.blobUrl);
      return null;
    });
  }, [character, vocal, dialogueNodes]);

  useEffect(() => {
    return () => {
      if (refAudioEl.current) {
        refAudioEl.current.pause();
        refAudioEl.current = null;
      }
    };
  }, []);

  const selectedNode =
    selectedLineId !== '__custom__'
      ? dialogueNodes.find((n) => String(n.node_id) === selectedLineId) ?? null
      : null;

  const handleToggleRefAudio = () => {
    if (refAudioEl.current) {
      refAudioEl.current.pause();
      refAudioEl.current = null;
    }
    if (playingRef || !selectedNode?.prosody) {
      setPlayingRef(false);
      return;
    }
    const audio = new Audio(
      audioSliceUrl(selectedNode.prosody.start_ms, selectedNode.prosody.end_ms),
    );
    refAudioEl.current = audio;
    setPlayingRef(true);
    audio.onended = () => setPlayingRef(false);
    audio.onerror = () => setPlayingRef(false);
    void audio.play();
  };

  const handleAudition = async (nextSeed?: number) => {
    const text = auditionText.trim();
    if (!text) return;
    const usedSeed = nextSeed ?? auditionSeed;
    setAuditionSeed(usedSeed);
    setAuditioning(true);
    setAuditionError(null);
    try {
      const res = await runAudition({
        node_id: selectedNode?.node_id,
        character_id: draftChar.character_id,
        text,
        emotion: auditionEmotion === '' ? undefined : auditionEmotion,
        style,
        seed: usedSeed,
        character_override: draftChar,
        vocal_override: draftVocal,
      });
      setAuditionResult((prev) => {
        if (prev) URL.revokeObjectURL(prev.blobUrl);
        return res;
      });
      onAuditionComplete();
    } catch (err) {
      setAuditionError(err instanceof Error ? err.message : String(err));
    } finally {
      setAuditioning(false);
    }
  };

  const patchChar = (updater: (c: CharacterSheet) => CharacterSheet) => {
    setDraftChar((prev) => updater(prev));
    setDirty(true);
  };

  const patchVocal = (updater: (v: VocalSheet) => VocalSheet) => {
    setDraftVocal((prev) => updater(prev));
    setDirty(true);
  };

  const addAlias = () => {
    const trimmed = newAlias.trim();
    if (!trimmed) return;
    patchChar((c) => {
      const existing = c.aliases ?? [];
      if (existing.some((a) => a.toLowerCase() === trimmed.toLowerCase())) return c;
      return { ...c, aliases: [...existing, trimmed] };
    });
    setNewAlias('');
  };

  const addSpeechTrait = () => {
    const trimmed = newTrait.trim();
    if (!trimmed) return;
    patchChar((c) => {
      const existing = c.anatomy.physical_speech_traits ?? [];
      if (existing.includes(trimmed)) return c;
      return {
        ...c,
        anatomy: { ...c.anatomy, physical_speech_traits: [...existing, trimmed] },
      };
    });
    setNewTrait('');
  };

  const addSecondaryTrait = () => {
    const trimmed = newSecondaryTrait.trim();
    if (!trimmed) return;
    patchChar((c) => {
      const existing = c.temperament.secondary_traits ?? [];
      if (existing.includes(trimmed)) return c;
      return {
        ...c,
        temperament: { ...c.temperament, secondary_traits: [...existing, trimmed] },
      };
    });
    setNewSecondaryTrait('');
  };

  const addArcModifier = () => {
    const nextArc: ArcModifier = {
      start_chapter: chapterIndex,
      end_chapter: chapterIndex,
      temperament_override: null,
      condition: '',
      delivery_shift: '',
    };
    patchChar((c) => ({ ...c, arc_modifiers: [...(c.arc_modifiers ?? []), nextArc] }));
  };

  const updateArc = (idx: number, patch: Partial<ArcModifier>) => {
    patchChar((c) => {
      const arcs = [...(c.arc_modifiers ?? [])];
      arcs[idx] = { ...arcs[idx], ...patch };
      return { ...c, arc_modifiers: arcs };
    });
  };

  const removeArc = (idx: number) => {
    patchChar((c) => ({
      ...c,
      arc_modifiers: (c.arc_modifiers ?? []).filter((_, i) => i !== idx),
    }));
  };

  const handleSave = async () => {
    await onSave(draftChar, draftVocal);
    setDirty(false);
  };

  const handleDelete = async () => {
    if (
      window.confirm(
        `Delete character "${draftChar.canonical_name}" (${draftChar.character_id}) from CastBible?`,
      )
    ) {
      await onDelete(draftChar.character_id);
    }
  };

  const evidenceQuotes = draftChar.anatomy.evidence_quotes ?? [];
  const arcs = draftChar.arc_modifiers ?? [];

  return (
    <Paper sx={{ p: 2.5 }}>
      {/* Header action bar */}
      <Stack
        direction={{ xs: 'column', sm: 'row' }}
        justifyContent="space-between"
        alignItems={{ xs: 'flex-start', sm: 'center' }}
        spacing={1.5}
        sx={{ mb: 2 }}
      >
        <Box>
          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap">
            <Typography variant="h6">{draftChar.canonical_name}</Typography>
            <Chip
              label={draftChar.character_id}
              size="small"
              sx={{ fontFamily: 'monospace', bgcolor: '#1e2430' }}
            />
            <Chip label={`${nodeCount} ch. nodes`} size="small" variant="outlined" />
            {draftVocal.reviewed_by && (
              <Chip
                label={`reviewed: ${draftVocal.reviewed_by}`}
                size="small"
                color={draftVocal.reviewed_by === 'human' ? 'primary' : 'secondary'}
                variant="outlined"
              />
            )}
            {dirty && <Chip label="Unsaved" size="small" color="warning" />}
          </Stack>
        </Box>

        <Stack direction="row" spacing={1}>
          <Button
            variant="outlined"
            color="error"
            startIcon={<DeleteOutlineIcon fontSize="small" />}
            onClick={handleDelete}
            disabled={saving}
          >
            Delete
          </Button>
          <Button
            variant="outlined"
            color="inherit"
            startIcon={<RestartAltIcon fontSize="small" />}
            onClick={() => {
              setDraftChar(cloneSheet(character));
              setDraftVocal(cloneSheet(vocal));
              setDirty(false);
            }}
            disabled={!dirty || saving}
          >
            Revert
          </Button>
          <Button
            variant="contained"
            startIcon={<SaveIcon fontSize="small" />}
            onClick={handleSave}
            disabled={!dirty || saving}
          >
            {saving ? 'Saving…' : 'Save Character'}
          </Button>
        </Stack>
      </Stack>

      <Divider sx={{ mb: 2.5 }} />

      {/* Layer 1: Identity & Physical Anatomy */}
      <Typography variant="subtitle2" color="primary" sx={{ mb: 1.5 }}>
        Layer 1 — Identity & Physical Vocal Anatomy
      </Typography>

      <Grid container spacing={2} sx={{ mb: 2 }}>
        <Grid size={{ xs: 12, sm: 6 }}>
          <TextField
            label="Canonical Name"
            fullWidth
            value={draftChar.canonical_name}
            onChange={(e) => patchChar((c) => ({ ...c, canonical_name: e.target.value }))}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6 }}>
          <TextField
            label="Social Role / Title"
            fullWidth
            placeholder="e.g. expedition leader, overseer, local lord"
            value={draftChar.social_role ?? ''}
            onChange={(e) =>
              patchChar((c) => ({ ...c, social_role: e.target.value || null }))
            }
          />
        </Grid>
        <Grid size={{ xs: 6, sm: 3 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Gender</InputLabel>
            <Select
              label="Gender"
              value={draftChar.anatomy.gender}
              onChange={(e) =>
                patchChar((c) => ({
                  ...c,
                  anatomy: { ...c.anatomy, gender: e.target.value as CharacterGender },
                }))
              }
            >
              {GENDER_OPTIONS.map((g) => (
                <MenuItem key={g} value={g}>
                  {g}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid size={{ xs: 6, sm: 3 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Age Band</InputLabel>
            <Select
              label="Age Band"
              value={draftChar.anatomy.age_band}
              onChange={(e) =>
                patchChar((c) => ({
                  ...c,
                  anatomy: { ...c.anatomy, age_band: e.target.value as AgeBand },
                }))
              }
            >
              {AGE_OPTIONS.map((a) => (
                <MenuItem key={a} value={a}>
                  {a}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid size={{ xs: 12, sm: 6 }}>
          <TextField
            label="Accent / Sociolect"
            fullWidth
            placeholder="e.g. rolled R, rural drawl, clipped formal diction"
            value={draftChar.anatomy.accent_or_sociolect ?? ''}
            onChange={(e) =>
              patchChar((c) => ({
                ...c,
                anatomy: {
                  ...c.anatomy,
                  accent_or_sociolect: e.target.value || null,
                },
              }))
            }
          />
        </Grid>
      </Grid>

      {/* Aliases */}
      <Box sx={{ mb: 2 }}>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.75 }}>
          Aliases (EN/FR titles, epithets, spelling variants matched across chapters)
        </Typography>
        <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap sx={{ mb: 1 }}>
          {(draftChar.aliases ?? []).map((alias) => (
            <Chip
              key={alias}
              label={alias}
              onDelete={() =>
                patchChar((c) => ({
                  ...c,
                  aliases: (c.aliases ?? []).filter((a) => a !== alias),
                }))
              }
            />
          ))}
        </Stack>
        <Stack direction="row" spacing={1} sx={{ maxWidth: 360 }}>
          <TextField
            placeholder="Add alias…"
            fullWidth
            value={newAlias}
            onChange={(e) => setNewAlias(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                addAlias();
              }
            }}
          />
          <Button variant="outlined" onClick={addAlias} startIcon={<AddIcon />}>
            Add
          </Button>
        </Stack>
      </Box>

      {/* Physical speech traits + Glokta Rule */}
      <Grid container spacing={2} alignItems="center" sx={{ mb: 2.5 }}>
        <Grid size={{ xs: 12, md: 7 }}>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.75 }}>
            Physical Speech Traits
          </Typography>
          <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap sx={{ mb: 1 }}>
            {(draftChar.anatomy.physical_speech_traits ?? []).map((trait) => (
              <Chip
                key={trait}
                label={trait}
                variant="outlined"
                onDelete={() =>
                  patchChar((c) => ({
                    ...c,
                    anatomy: {
                      ...c.anatomy,
                      physical_speech_traits: (c.anatomy.physical_speech_traits ?? []).filter(
                        (t) => t !== trait,
                      ),
                    },
                  }))
                }
              />
            ))}
          </Stack>
          <Stack direction="row" spacing={1} sx={{ maxWidth: 360 }}>
            <TextField
              placeholder="e.g. raspy whisper, heavy lisp, gravelly…"
              fullWidth
              value={newTrait}
              onChange={(e) => setNewTrait(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  addSpeechTrait();
                }
              }}
            />
            <Button variant="outlined" onClick={addSpeechTrait} startIcon={<AddIcon />}>
              Add
            </Button>
          </Stack>
        </Grid>

        <Grid size={{ xs: 12, md: 5 }}>
          <Paper variant="outlined" sx={{ p: 1.5, bgcolor: '#12161e' }}>
            <FormControlLabel
              control={
                <Switch
                  checked={draftChar.anatomy.apply_to_internal_monologue}
                  onChange={(e) =>
                    patchChar((c) => ({
                      ...c,
                      anatomy: {
                        ...c.anatomy,
                        apply_to_internal_monologue: e.target.checked,
                      },
                    }))
                  }
                />
              }
              label={
                <Box>
                  <Typography variant="body2" sx={{ fontWeight: 500 }}>
                    Apply traits to Internal Monologue
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    Keep OFF (Glokta Rule) so physical vocal shifts apply to spoken dialogue only.
                  </Typography>
                </Box>
              }
            />
          </Paper>
        </Grid>
      </Grid>

      <Divider sx={{ my: 2.5 }} />

      {/* Layer 2: Core Temperament & Social Posture */}
      <Typography variant="subtitle2" color="primary" sx={{ mb: 1.5 }}>
        Layer 2 — Core Temperament & Social Posture
      </Typography>

      <Grid container spacing={2} sx={{ mb: 2 }}>
        <Grid size={{ xs: 12, sm: 6 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Social Posture (Baseline Attitude)</InputLabel>
            <Select
              label="Social Posture (Baseline Attitude)"
              value={draftChar.social_posture ?? 'neutral'}
              onChange={(e) =>
                patchChar((c) => ({
                  ...c,
                  social_posture: e.target.value as SocialPosture,
                }))
              }
            >
              {SOCIAL_POSTURE_OPTIONS.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>
                  {opt.label}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid size={{ xs: 12, sm: 6 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Primary Temperament</InputLabel>
            <Select
              label="Primary Temperament"
              value={draftChar.temperament.primary}
              onChange={(e) =>
                patchChar((c) => ({
                  ...c,
                  temperament: {
                    ...c.temperament,
                    primary: e.target.value as TemperamentKind,
                  },
                }))
              }
            >
              {TEMPERAMENT_OPTIONS.map((t) => (
                <MenuItem key={t} value={t}>
                  {t}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
      </Grid>

      <Box sx={{ mb: 2.5 }}>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.75 }}>
          Secondary Temperament Traits
        </Typography>
        <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap sx={{ mb: 1 }}>
          {(draftChar.temperament.secondary_traits ?? []).map((t) => (
            <Chip
              key={t}
              label={t}
              variant="outlined"
              onDelete={() =>
                patchChar((c) => ({
                  ...c,
                  temperament: {
                    ...c.temperament,
                    secondary_traits: (c.temperament.secondary_traits ?? []).filter((x) => x !== t),
                  },
                }))
              }
            />
          ))}
        </Stack>
        <Stack direction="row" spacing={1} sx={{ maxWidth: 360 }}>
          <TextField
            placeholder="e.g. suspicious, guarded, dry humor…"
            fullWidth
            value={newSecondaryTrait}
            onChange={(e) => setNewSecondaryTrait(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                addSecondaryTrait();
              }
            }}
          />
          <Button variant="outlined" onClick={addSecondaryTrait} startIcon={<AddIcon />}>
            Add
          </Button>
        </Stack>
      </Box>

      <Divider sx={{ my: 2.5 }} />

      {/* Layer 3: Chapter Arc Modifiers */}
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Typography variant="subtitle2" color="primary">
          Layer 3 — Chapter-Scoped Arc Modifiers ({arcs.length})
        </Typography>
        <Button size="small" variant="outlined" startIcon={<AddIcon />} onClick={addArcModifier}>
          Add Chapter Arc
        </Button>
      </Stack>

      {arcs.length === 0 ? (
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
          No chapter arc modifiers defined. Add one to model temporary states (e.g. captive,
          wounded, intimidated in specific chapters).
        </Typography>
      ) : (
        <Stack spacing={1.5} sx={{ mb: 2.5 }}>
          {arcs.map((arc, idx) => {
            const activeHere =
              chapterIndex >= arc.start_chapter &&
              (arc.end_chapter == null || chapterIndex <= arc.end_chapter);
            return (
              <Paper
                key={idx}
                variant="outlined"
                sx={{
                  p: 1.5,
                  bgcolor: '#12161e',
                  borderColor: activeHere ? 'primary.main' : '#252b37',
                }}
              >
                <Grid container spacing={1.5} alignItems="center">
                  <Grid size={{ xs: 4, sm: 2 }}>
                    <TextField
                      label="Start Ch."
                      type="number"
                      fullWidth
                      value={arc.start_chapter}
                      onChange={(e) =>
                        updateArc(idx, { start_chapter: Math.max(1, Number(e.target.value) || 1) })
                      }
                    />
                  </Grid>
                  <Grid size={{ xs: 4, sm: 2 }}>
                    <TextField
                      label="End Ch."
                      type="number"
                      placeholder="∞"
                      fullWidth
                      value={arc.end_chapter ?? ''}
                      onChange={(e) =>
                        updateArc(idx, {
                          end_chapter: e.target.value === '' ? null : Math.max(1, Number(e.target.value)),
                        })
                      }
                    />
                  </Grid>
                  <Grid size={{ xs: 4, sm: 3 }}>
                    <FormControl fullWidth size="small">
                      <InputLabel>Temp. Override</InputLabel>
                      <Select
                        label="Temp. Override"
                        value={arc.temperament_override ?? ''}
                        onChange={(e) => {
                          const raw = e.target.value as string;
                          updateArc(idx, {
                            temperament_override:
                              raw === '' ? null : (raw as TemperamentKind),
                          });
                        }}
                      >
                        <MenuItem value="">(none)</MenuItem>
                        {TEMPERAMENT_OPTIONS.map((t) => (
                          <MenuItem key={t} value={t}>
                            {t}
                          </MenuItem>
                        ))}
                      </Select>
                    </FormControl>
                  </Grid>
                  <Grid size={{ xs: 10, sm: 4 }}>
                    <TextField
                      label="Condition"
                      fullWidth
                      placeholder="e.g. prisoner, exhausted"
                      value={arc.condition}
                      onChange={(e) => updateArc(idx, { condition: e.target.value })}
                    />
                  </Grid>
                  <Grid size={{ xs: 2, sm: 1 }} sx={{ textAlign: 'right' }}>
                    <Tooltip title="Remove arc modifier">
                      <IconButton size="small" color="error" onClick={() => removeArc(idx)}>
                        <DeleteOutlineIcon fontSize="small" />
                      </IconButton>
                    </Tooltip>
                  </Grid>
                  <Grid size={{ xs: 12 }}>
                    <TextField
                      label="Delivery Shift"
                      fullWidth
                      placeholder="e.g. hesitant, quieter, clipped fearful replies"
                      value={arc.delivery_shift}
                      onChange={(e) => updateArc(idx, { delivery_shift: e.target.value })}
                    />
                  </Grid>
                </Grid>
              </Paper>
            );
          })}
        </Stack>
      )}

      <Divider sx={{ my: 2.5 }} />

      {/* Compiled Vocal Sheet & Acoustic Overrides */}
      <Typography variant="subtitle2" color="primary" sx={{ mb: 1.5 }}>
        Compiled Vocal Sheet & Explicit ICL Overrides
      </Typography>

      <Grid container spacing={2} sx={{ mb: 2 }}>
        <Grid size={{ xs: 6, sm: 3 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Placement</InputLabel>
            <Select
              label="Placement"
              value={draftVocal.placement}
              onChange={(e) =>
                patchVocal((v) => ({ ...v, placement: e.target.value as VocalPlacement }))
              }
            >
              {PLACEMENT_OPTIONS.map((o) => (
                <MenuItem key={o} value={o}>
                  {o}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid size={{ xs: 6, sm: 3 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Grain</InputLabel>
            <Select
              label="Grain"
              value={draftVocal.grain}
              onChange={(e) => patchVocal((v) => ({ ...v, grain: e.target.value as VocalGrain }))}
            >
              {GRAIN_OPTIONS.map((o) => (
                <MenuItem key={o} value={o}>
                  {o}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid size={{ xs: 6, sm: 3 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Cadence</InputLabel>
            <Select
              label="Cadence"
              value={draftVocal.cadence}
              onChange={(e) =>
                patchVocal((v) => ({ ...v, cadence: e.target.value as BaseCadence }))
              }
            >
              {CADENCE_OPTIONS.map((o) => (
                <MenuItem key={o} value={o}>
                  {o}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid size={{ xs: 6, sm: 3 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Diction Attitude</InputLabel>
            <Select
              label="Diction Attitude"
              value={draftVocal.attitude}
              onChange={(e) =>
                patchVocal((v) => ({ ...v, attitude: e.target.value as DictionAttitude }))
              }
            >
              {ATTITUDE_OPTIONS.map((o) => (
                <MenuItem key={o} value={o}>
                  {o}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>

        <Grid size={{ xs: 12, sm: 8 }}>
          <TextField
            label="Acting Cue"
            fullWidth
            value={draftVocal.acting_cue}
            onChange={(e) => patchVocal((v) => ({ ...v, acting_cue: e.target.value }))}
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 4 }}>
          <FormControl fullWidth size="small">
            <InputLabel>Anchor Emotion Bias</InputLabel>
            <Select
              label="Anchor Emotion Bias"
              value={draftVocal.anchor_bias ?? ''}
              onChange={(e) => {
                const raw = e.target.value as string;
                patchVocal((v) => ({
                  ...v,
                  anchor_bias: raw === '' ? null : (raw as EmotionBucket),
                }));
              }}
            >
              <MenuItem value="">Auto (from block emotion)</MenuItem>
              {EMOTION_OPTIONS.map((emo) => (
                <MenuItem key={emo} value={emo}>
                  {emo}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
      </Grid>

      {/* Sliders: Pitch, Pace, RMS */}
      <Grid container spacing={2.5} sx={{ mb: 2 }}>
        <Grid size={{ xs: 12, md: 4 }}>
          <Paper variant="outlined" sx={{ p: 1.5, bgcolor: '#12161e' }}>
            <Stack direction="row" justifyContent="space-between" alignItems="center">
              <Typography variant="caption" color="text.secondary">
                Pitch Override (semitones)
              </Typography>
              <Stack direction="row" spacing={0.5} alignItems="center">
                <Typography variant="caption" sx={{ fontFamily: 'monospace', fontWeight: 600 }}>
                  {draftVocal.pitch_shift_override_st == null
                    ? 'Auto'
                    : `${draftVocal.pitch_shift_override_st >= 0 ? '+' : ''}${draftVocal.pitch_shift_override_st.toFixed(1)} st`}
                </Typography>
                {draftVocal.pitch_shift_override_st != null && (
                  <Chip
                    label="Auto"
                    size="small"
                    onClick={() => patchVocal((v) => ({ ...v, pitch_shift_override_st: null }))}
                    sx={{ height: 18, fontSize: 10 }}
                  />
                )}
              </Stack>
            </Stack>
            <Slider
              size="small"
              min={-3}
              max={3}
              step={0.1}
              value={draftVocal.pitch_shift_override_st ?? 0}
              onChange={(_, val) =>
                patchVocal((v) => ({ ...v, pitch_shift_override_st: val as number }))
              }
              marks={[
                { value: -3, label: '-3' },
                { value: 0, label: '0' },
                { value: 3, label: '+3' },
              ]}
            />
          </Paper>
        </Grid>

        <Grid size={{ xs: 12, md: 4 }}>
          <Paper variant="outlined" sx={{ p: 1.5, bgcolor: '#12161e' }}>
            <Stack direction="row" justifyContent="space-between" alignItems="center">
              <Typography variant="caption" color="text.secondary">
                Pace Scale Override (WSOLA prompt)
              </Typography>
              <Stack direction="row" spacing={0.5} alignItems="center">
                <Typography variant="caption" sx={{ fontFamily: 'monospace', fontWeight: 600 }}>
                  {draftVocal.pace_scale_override == null
                    ? 'Auto'
                    : `${draftVocal.pace_scale_override.toFixed(2)}x`}
                </Typography>
                {draftVocal.pace_scale_override != null && (
                  <Chip
                    label="Auto"
                    size="small"
                    onClick={() => patchVocal((v) => ({ ...v, pace_scale_override: null }))}
                    sx={{ height: 18, fontSize: 10 }}
                  />
                )}
              </Stack>
            </Stack>
            <Slider
              size="small"
              min={0.84}
              max={1.18}
              step={0.01}
              value={draftVocal.pace_scale_override ?? 1.0}
              onChange={(_, val) =>
                patchVocal((v) => ({ ...v, pace_scale_override: val as number }))
              }
              marks={[
                { value: 0.85, label: '0.85x' },
                { value: 1.0, label: '1.0x' },
                { value: 1.15, label: '1.15x' },
              ]}
            />
          </Paper>
        </Grid>

        <Grid size={{ xs: 12, md: 4 }}>
          <Paper variant="outlined" sx={{ p: 1.5, bgcolor: '#12161e' }}>
            <Stack direction="row" justifyContent="space-between" alignItems="center">
              <Typography variant="caption" color="text.secondary">
                RMS Loudness Offset (dB)
              </Typography>
              <Stack direction="row" spacing={0.5} alignItems="center">
                <Typography variant="caption" sx={{ fontFamily: 'monospace', fontWeight: 600 }}>
                  {draftVocal.rms_offset_override_db == null
                    ? 'Auto'
                    : `${draftVocal.rms_offset_override_db >= 0 ? '+' : ''}${draftVocal.rms_offset_override_db.toFixed(1)} dB`}
                </Typography>
                {draftVocal.rms_offset_override_db != null && (
                  <Chip
                    label="Auto"
                    size="small"
                    onClick={() => patchVocal((v) => ({ ...v, rms_offset_override_db: null }))}
                    sx={{ height: 18, fontSize: 10 }}
                  />
                )}
              </Stack>
            </Stack>
            <Slider
              size="small"
              min={-3}
              max={3}
              step={0.1}
              value={draftVocal.rms_offset_override_db ?? 0}
              onChange={(_, val) =>
                patchVocal((v) => ({ ...v, rms_offset_override_db: val as number }))
              }
              marks={[
                { value: -3, label: '-3' },
                { value: 0, label: '0' },
                { value: 3, label: '+3' },
              ]}
            />
          </Paper>
        </Grid>
      </Grid>

      {/* Optional custom reference anchor */}
      <Grid container spacing={2} sx={{ mb: 2 }}>
        <Grid size={{ xs: 12, sm: 6 }}>
          <TextField
            label="Custom ICL Reference Anchor WAV (optional)"
            fullWidth
            placeholder="e.g. anchors/character_voice.wav"
            value={draftVocal.custom_anchor_wav ?? ''}
            onChange={(e) =>
              patchVocal((v) => ({ ...v, custom_anchor_wav: e.target.value || null }))
            }
          />
        </Grid>
        <Grid size={{ xs: 12, sm: 6 }}>
          <TextField
            label="Custom Anchor Transcript Text (optional)"
            fullWidth
            placeholder="Exact transcript of custom WAV clip…"
            value={draftVocal.custom_anchor_text ?? ''}
            onChange={(e) =>
              patchVocal((v) => ({ ...v, custom_anchor_text: e.target.value || null }))
            }
          />
        </Grid>
      </Grid>

      {/* Live Voice Audition Workbench */}
      <Paper
        variant="outlined"
        sx={{
          p: 2,
          mb: 2,
          bgcolor: '#12161e',
          borderColor: auditionAvailable ? 'rgba(229, 160, 68, 0.4)' : '#252b37',
        }}
      >
        <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
          <Stack direction="row" spacing={1} alignItems="center">
            <RecordVoiceOverIcon color="primary" fontSize="small" />
            <Typography variant="subtitle2" color="primary">
              Live Voice Audition (uses live draft sliders before saving)
            </Typography>
          </Stack>
          {!auditionAvailable && (
            <Chip
              label="Pass --base-model-dir & --anchors-dir to enable GPU TTS"
              size="small"
              variant="outlined"
            />
          )}
        </Stack>

        <Grid container spacing={1.5} sx={{ mb: 1.5 }}>
          <Grid size={{ xs: 12, md: 8 }}>
            <FormControl fullWidth size="small">
              <InputLabel>Book Dialogue Line</InputLabel>
              <Select
                label="Book Dialogue Line"
                value={selectedLineId}
                onChange={(e) => {
                  const val = e.target.value as string;
                  setSelectedLineId(val);
                  if (val !== '__custom__') {
                    const found = dialogueNodes.find((n) => String(n.node_id) === val);
                    if (found) setAuditionText(found.fr_text);
                  }
                }}
              >
                {dialogueNodes.slice(0, 40).map((n) => (
                  <MenuItem key={n.node_id} value={String(n.node_id)}>
                    #{n.node_id} [{n.directive.emotion}] {n.fr_text.slice(0, 82)}
                    {n.fr_text.length > 82 ? '…' : ''}
                  </MenuItem>
                ))}
                <MenuItem value="__custom__">Custom test sentence…</MenuItem>
              </Select>
            </FormControl>
          </Grid>

          <Grid size={{ xs: 12, md: 4 }}>
            <FormControl fullWidth size="small">
              <InputLabel>Emotion Override</InputLabel>
              <Select
                label="Emotion Override"
                value={auditionEmotion}
                onChange={(e) => {
                  const raw = e.target.value as string;
                  setAuditionEmotion(raw === '' ? '' : (raw as EmotionBucket));
                }}
              >
                <MenuItem value="">Auto (line + anchor bias)</MenuItem>
                {EMOTION_OPTIONS.map((emo) => (
                  <MenuItem key={emo} value={emo}>
                    {emo}
                  </MenuItem>
                ))}
              </Select>
            </FormControl>
          </Grid>

          <Grid size={{ xs: 12 }}>
            <TextField
              fullWidth
              multiline
              minRows={1}
              maxRows={3}
              label="French line to synthesize"
              value={auditionText}
              onChange={(e) => setAuditionText(e.target.value)}
            />
          </Grid>
        </Grid>

        <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
          <Button
            variant="contained"
            color="primary"
            startIcon={
              auditioning ? (
                <CircularProgress size={14} color="inherit" />
              ) : (
                <RecordVoiceOverIcon fontSize="small" />
              )
            }
            disabled={!auditionAvailable || auditioning || !auditionText.trim()}
            onClick={() => void handleAudition(101)}
          >
            {auditioning ? 'Synthesizing…' : 'Audition Voice'}
          </Button>

          {auditionResult && (
            <Tooltip title="Synthesize another random seed take">
              <Button
                variant="outlined"
                color="primary"
                startIcon={<CasinoIcon fontSize="small" />}
                disabled={!auditionAvailable || auditioning}
                onClick={() => void handleAudition(auditionSeed + 37)}
              >
                Re-roll
              </Button>
            </Tooltip>
          )}

          {hasAudio && selectedNode?.prosody && (
            <Button
              variant="outlined"
              color="secondary"
              startIcon={playingRef ? <StopIcon fontSize="small" /> : <PlayArrowIcon fontSize="small" />}
              onClick={handleToggleRefAudio}
            >
              {playingRef ? 'Stop Human Ref' : 'Play Human Ref'}
            </Button>
          )}
        </Stack>

        {auditionError && (
          <Alert severity="error" variant="outlined" sx={{ mt: 1.5 }}>
            {auditionError}
          </Alert>
        )}

        {auditionResult && (
          <Stack
            direction={{ xs: 'column', sm: 'row' }}
            spacing={1.5}
            alignItems={{ xs: 'stretch', sm: 'center' }}
            sx={{ mt: 1.5, pt: 1.5, borderTop: '1px dashed #252b37' }}
          >
            <audio
              key={auditionResult.blobUrl}
              controls
              autoPlay
              src={auditionResult.blobUrl}
              style={{ height: 34, flexGrow: 1 }}
            />
            <Stack direction="row" spacing={0.5} flexWrap="wrap" useFlexGap>
              <Chip
                label={`${auditionResult.durationSecs.toFixed(1)}s`}
                size="small"
                sx={{ fontFamily: 'monospace' }}
              />
              <Chip
                label={`gen ${(auditionResult.wallMs / 1000).toFixed(1)}s · RTF ${auditionResult.rtf.toFixed(2)}`}
                size="small"
                sx={{ fontFamily: 'monospace' }}
              />
              <Chip
                label={`${auditionResult.emotion} · ${auditionResult.pitchSt >= 0 ? '+' : ''}${auditionResult.pitchSt.toFixed(1)}st · ${auditionResult.pace.toFixed(2)}x`}
                size="small"
                color="primary"
                variant="outlined"
                sx={{ fontFamily: 'monospace' }}
              />
            </Stack>
          </Stack>
        )}
      </Paper>

      {/* Grounded Evidence Quotes */}
      {evidenceQuotes.length > 0 && (
        <Accordion
          disableGutters
          sx={{ bgcolor: '#12161e', border: '1px solid #252b37', '&:before': { display: 'none' } }}
        >
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600 }}>
              GROUNDED BOOK EVIDENCE QUOTES ({evidenceQuotes.length})
            </Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Stack spacing={0.75}>
              {evidenceQuotes.map((q, i) => (
                <Typography
                  key={i}
                  variant="body2"
                  color="text.secondary"
                  sx={{ fontStyle: 'italic', borderLeft: '2px solid #303847', pl: 1.5 }}
                >
                  {q}
                </Typography>
              ))}
            </Stack>
          </AccordionDetails>
        </Accordion>
      )}
    </Paper>
  );
};
