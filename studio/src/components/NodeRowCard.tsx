import React, { useEffect, useMemo, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  FormControl,
  IconButton,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Slider,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import CasinoIcon from '@mui/icons-material/Casino';
import CloseIcon from '@mui/icons-material/Close';
import PlayArrowIcon from '@mui/icons-material/PlayArrow';
import RecordVoiceOverIcon from '@mui/icons-material/RecordVoiceOver';
import StopIcon from '@mui/icons-material/Stop';
import SaveIcon from '@mui/icons-material/Save';
import RestartAltIcon from '@mui/icons-material/RestartAlt';
import { runAudition } from '../api/client';
import type {
  AuditionResult,
  DeliveryNode,
  EmotionBucket,
  NodeReviewPatch,
  Pacing,
  ProjectedWordEmphasis,
  ReadingStyle,
  RhetoricalStance,
  SegmentKind,
} from '../types/liseor';
import {
  EMOTION_OPTIONS,
  PACING_OPTIONS,
  SEGMENT_KIND_OPTIONS,
  STANCE_OPTIONS,
} from '../types/liseor';

interface NodeRowCardProps {
  node: DeliveryNode;
  speakerChoices: { id: string; label: string }[];
  hasAudio: boolean;
  auditionAvailable: boolean;
  style: ReadingStyle;
  isPlaying: boolean;
  onPlayToggle: (node: DeliveryNode) => void;
  onSave: (patch: NodeReviewPatch) => Promise<void>;
  onAuditionComplete: () => void;
}

function formatMs(ms: number): string {
  const secs = ms / 1000;
  const m = Math.floor(secs / 60);
  const s = (secs % 60).toFixed(1).padStart(4, '0');
  return `${m}:${s}`;
}

function extractFrenchWords(text: string): string[] {
  return text
    .split(/[^A-Za-zÀ-ÖØ-öø-ÿŒœÆæ'-]+/)
    .map((w) => w.replace(/^['-]+|['-]+$/g, ''))
    .filter((w) => w.length > 0);
}

export const NodeRowCard: React.FC<NodeRowCardProps> = ({
  node,
  speakerChoices,
  hasAudio,
  auditionAvailable,
  style,
  isPlaying,
  onPlayToggle,
  onSave,
  onAuditionComplete,
}) => {
  const [speakerId, setSpeakerId] = useState(node.speaker_id);
  const [segmentKind, setSegmentKind] = useState<SegmentKind>(node.segment_kind);
  const [emotion, setEmotion] = useState<EmotionBucket>(node.directive.emotion);
  const [stance, setStance] = useState<RhetoricalStance | ''>(node.rhetorical_stance ?? '');
  const [pacing, setPacing] = useState<Pacing>(node.directive.pacing);
  const [intensity, setIntensity] = useState<number>(node.directive.intensity);
  const [pauseBefore, setPauseBefore] = useState<number>(node.pause_before_ms);
  const [pauseAfter, setPauseAfter] = useState<number>(node.pause_after_ms);
  const [frText, setFrText] = useState<string>(node.fr_text);
  const [emphases, setEmphases] = useState<ProjectedWordEmphasis[]>(node.word_emphases ?? []);
  const [saving, setSaving] = useState(false);
  const [auditioning, setAuditioning] = useState(false);
  const [auditionSeed, setAuditionSeed] = useState(101);
  const [auditionError, setAuditionError] = useState<string | null>(null);
  const [auditionResult, setAuditionResult] = useState<AuditionResult | null>(null);

  useEffect(() => {
    return () => {
      setAuditionResult((prev) => {
        if (prev) URL.revokeObjectURL(prev.blobUrl);
        return null;
      });
    };
  }, [node.node_id]);

  const handleAudition = async (nextSeed?: number) => {
    const usedSeed = nextSeed ?? auditionSeed;
    setAuditionSeed(usedSeed);
    setAuditioning(true);
    setAuditionError(null);
    try {
      const res = await runAudition({
        node_id: node.node_id,
        character_id: speakerId,
        text: frText,
        emotion,
        pacing,
        intensity,
        style,
        seed: usedSeed,
        word_emphases: emphases,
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

  useEffect(() => {
    setSpeakerId(node.speaker_id);
    setSegmentKind(node.segment_kind);
    setEmotion(node.directive.emotion);
    setStance(node.rhetorical_stance ?? '');
    setPacing(node.directive.pacing);
    setIntensity(node.directive.intensity);
    setPauseBefore(node.pause_before_ms);
    setPauseAfter(node.pause_after_ms);
    setFrText(node.fr_text);
    setEmphases(node.word_emphases ?? []);
  }, [node]);

  const dirty = useMemo(() => {
    return (
      speakerId !== node.speaker_id ||
      segmentKind !== node.segment_kind ||
      emotion !== node.directive.emotion ||
      stance !== (node.rhetorical_stance ?? '') ||
      pacing !== node.directive.pacing ||
      Math.abs(intensity - node.directive.intensity) > 0.005 ||
      pauseBefore !== node.pause_before_ms ||
      pauseAfter !== node.pause_after_ms ||
      frText !== node.fr_text ||
      JSON.stringify(emphases) !== JSON.stringify(node.word_emphases ?? [])
    );
  }, [
    speakerId,
    segmentKind,
    emotion,
    stance,
    pacing,
    intensity,
    pauseBefore,
    pauseAfter,
    frText,
    emphases,
    node,
  ]);

  const frWords = useMemo(() => extractFrenchWords(frText), [frText]);

  const toggleWordEmphasis = (word: string, index: number) => {
    setEmphases((prev) => {
      const exists = prev.some(
        (e) => e.fr_word.toLowerCase() === word.toLowerCase() && e.fr_word_index === index,
      );
      if (exists) {
        return prev.filter(
          (e) => !(e.fr_word.toLowerCase() === word.toLowerCase() && e.fr_word_index === index),
        );
      }
      const next: ProjectedWordEmphasis = {
        source_word: word,
        fr_word: word,
        fr_word_index: index,
        fr_relative_pos: frWords.length > 0 ? (index + 0.5) / frWords.length : 0.5,
        source_elongation_ratio: 1.5,
        source_z_duration: 1.6,
        alignment_confidence: 1.0,
        target_vowel_stretch_ms: 60,
      };
      return [...prev, next];
    });
  };

  const updateEmphasisStretch = (index: number, stretchMs: number) => {
    setEmphases((prev) =>
      prev.map((e, i) => (i === index ? { ...e, target_vowel_stretch_ms: stretchMs } : e)),
    );
  };

  const handleReset = () => {
    setSpeakerId(node.speaker_id);
    setSegmentKind(node.segment_kind);
    setEmotion(node.directive.emotion);
    setStance(node.rhetorical_stance ?? '');
    setPacing(node.directive.pacing);
    setIntensity(node.directive.intensity);
    setPauseBefore(node.pause_before_ms);
    setPauseAfter(node.pause_after_ms);
    setFrText(node.fr_text);
    setEmphases(node.word_emphases ?? []);
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave({
        node_id: node.node_id,
        speaker_id: speakerId,
        segment_kind: segmentKind,
        emotion,
        rhetorical_stance: stance === '' ? null : stance,
        pacing,
        intensity,
        pause_before_ms: pauseBefore,
        pause_after_ms: pauseAfter,
        fr_text: frText,
        word_emphases: emphases,
      });
    } finally {
      setSaving(false);
    }
  };

  const allSpeakerChoices = useMemo(() => {
    if (speakerChoices.some((s) => s.id === speakerId)) return speakerChoices;
    return [...speakerChoices, { id: speakerId, label: speakerId }];
  }, [speakerChoices, speakerId]);

  return (
    <Paper
      sx={{
        p: 1.5,
        borderColor: dirty
          ? 'primary.main'
          : node.needs_llm_escalation
            ? 'rgba(237, 108, 2, 0.5)'
            : '#252b37',
      }}
    >
      {/* Top metadata strip */}
      <Stack
        direction="row"
        alignItems="center"
        justifyContent="space-between"
        flexWrap="wrap"
        spacing={1}
        sx={{ mb: 1.25 }}
      >
        <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap">
          <Chip
            label={`#${node.node_id}`}
            size="small"
            sx={{ fontFamily: 'monospace', bgcolor: '#1d2330', height: 22 }}
          />
          <Chip
            label={`P${node.paragraph_id}`}
            size="small"
            variant="outlined"
            sx={{ height: 22, borderColor: '#303847' }}
          />
          <Chip
            label={node.attribution_source}
            size="small"
            color={node.attribution_source === 'human_reviewed' ? 'primary' : 'default'}
            variant="outlined"
            sx={{ height: 22 }}
          />
          {node.speech_verb && (
            <Chip
              label={`verb: ${node.speech_verb}`}
              size="small"
              sx={{ height: 22, bgcolor: '#1a202c' }}
            />
          )}
          {node.needs_llm_escalation && (
            <Tooltip title={(node.escalation_reasons ?? []).join(', ') || 'Flagged for review'}>
              <Chip label="Needs Review" size="small" color="warning" sx={{ height: 22 }} />
            </Tooltip>
          )}
          {node.prosody && (
            <Typography variant="caption" color="text.secondary" sx={{ fontFamily: 'monospace' }}>
              {formatMs(node.prosody.start_ms)}–{formatMs(node.prosody.end_ms)} · zRMS{' '}
              {node.prosody.z_rms >= 0 ? '+' : ''}
              {node.prosody.z_rms.toFixed(1)}
              {node.prosody.f0_median_hz ? ` · ${Math.round(node.prosody.f0_median_hz)}Hz` : ''}
            </Typography>
          )}
        </Stack>

        <Stack direction="row" spacing={0.75} alignItems="center">
          {hasAudio && node.prosody && (
            <Tooltip title={isPlaying ? 'Stop reference audio' : 'Play human reference audio slice'}>
              <IconButton
                size="small"
                color={isPlaying ? 'primary' : 'secondary'}
                onClick={() => onPlayToggle(node)}
                sx={{ border: '1px solid #303847' }}
              >
                {isPlaying ? <StopIcon fontSize="small" /> : <PlayArrowIcon fontSize="small" />}
              </IconButton>
            </Tooltip>
          )}
          {auditionAvailable && (
            <Tooltip title="Synthesize this line live with Qwen3-TTS using current settings">
              <Button
                size="small"
                variant="outlined"
                color="primary"
                startIcon={
                  auditioning ? (
                    <CircularProgress size={13} color="inherit" />
                  ) : (
                    <RecordVoiceOverIcon fontSize="small" />
                  )
                }
                disabled={auditioning || !frText.trim()}
                onClick={() => void handleAudition(101)}
              >
                {auditioning ? 'TTS…' : 'Test TTS'}
              </Button>
            </Tooltip>
          )}
          {dirty && (
            <>
              <Button
                size="small"
                variant="outlined"
                color="inherit"
                startIcon={<RestartAltIcon fontSize="small" />}
                onClick={handleReset}
                disabled={saving}
              >
                Revert
              </Button>
              <Button
                size="small"
                variant="contained"
                startIcon={<SaveIcon fontSize="small" />}
                onClick={handleSave}
                disabled={saving}
              >
                {saving ? 'Saving…' : 'Save'}
              </Button>
            </>
          )}
        </Stack>
      </Stack>

      {/* Bilingual text */}
      <TextField
        fullWidth
        multiline
        minRows={1}
        maxRows={4}
        value={frText}
        onChange={(e) => setFrText(e.target.value)}
        sx={{
          mb: 0.75,
          '& .MuiInputBase-input': { fontSize: 13.5, lineHeight: 1.45 },
        }}
      />
      {node.en_text && node.en_text.trim() !== frText.trim() && (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 1.25 }}>
          EN: {node.en_text}
        </Typography>
      )}

      {/* Controls row */}
      <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap alignItems="center" sx={{ mb: 1 }}>
        <FormControl size="small" sx={{ minWidth: 130 }}>
          <InputLabel>Kind</InputLabel>
          <Select
            label="Kind"
            value={segmentKind}
            onChange={(e) => setSegmentKind(e.target.value as SegmentKind)}
          >
            {SEGMENT_KIND_OPTIONS.map((k) => (
              <MenuItem key={k} value={k}>
                {k}
              </MenuItem>
            ))}
          </Select>
        </FormControl>

        <FormControl size="small" sx={{ minWidth: 165 }}>
          <InputLabel>Speaker</InputLabel>
          <Select
            label="Speaker"
            value={speakerId}
            onChange={(e) => setSpeakerId(e.target.value)}
          >
            {allSpeakerChoices.map((s) => (
              <MenuItem key={s.id} value={s.id}>
                {s.label}
              </MenuItem>
            ))}
          </Select>
        </FormControl>

        <FormControl size="small" sx={{ minWidth: 120 }}>
          <InputLabel>Emotion</InputLabel>
          <Select
            label="Emotion"
            value={emotion}
            onChange={(e) => setEmotion(e.target.value as EmotionBucket)}
          >
            {EMOTION_OPTIONS.map((e) => (
              <MenuItem key={e} value={e}>
                {e}
              </MenuItem>
            ))}
          </Select>
        </FormControl>

        <FormControl size="small" sx={{ minWidth: 130 }}>
          <InputLabel>Stance</InputLabel>
          <Select
            label="Stance"
            value={stance}
            onChange={(e) => setStance(e.target.value as RhetoricalStance | '')}
          >
            <MenuItem value="">(none)</MenuItem>
            {STANCE_OPTIONS.map((s) => (
              <MenuItem key={s} value={s}>
                {s}
              </MenuItem>
            ))}
          </Select>
        </FormControl>

        <FormControl size="small" sx={{ minWidth: 105 }}>
          <InputLabel>Pacing</InputLabel>
          <Select
            label="Pacing"
            value={pacing}
            onChange={(e) => setPacing(e.target.value as Pacing)}
          >
            {PACING_OPTIONS.map((p) => (
              <MenuItem key={p} value={p}>
                {p}
              </MenuItem>
            ))}
          </Select>
        </FormControl>

        <Box sx={{ width: 115, px: 1 }}>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
            Intensity {intensity.toFixed(2)}
          </Typography>
          <Slider
            size="small"
            min={0}
            max={1}
            step={0.05}
            value={intensity}
            onChange={(_, v) => setIntensity(v as number)}
            sx={{ py: 0.5 }}
          />
        </Box>

        <TextField
          label="Pause pre (ms)"
          type="number"
          sx={{ width: 110 }}
          value={pauseBefore}
          onChange={(e) => setPauseBefore(Math.max(0, Number(e.target.value) || 0))}
        />
        <TextField
          label="Pause post (ms)"
          type="number"
          sx={{ width: 110 }}
          value={pauseAfter}
          onChange={(e) => setPauseAfter(Math.max(0, Number(e.target.value) || 0))}
        />
      </Stack>

      {/* Tonic vowel word emphases selector */}
      {frWords.length > 0 && (
        <Box sx={{ pt: 0.75, borderTop: '1px dashed #252b37' }}>
          <Stack direction="row" spacing={0.5} flexWrap="wrap" useFlexGap alignItems="center">
            <Typography variant="caption" color="text.secondary" sx={{ mr: 0.5 }}>
              Tonic stretch:
            </Typography>
            {frWords.slice(0, 28).map((w, idx) => {
              const matchIdx = emphases.findIndex(
                (e) =>
                  e.fr_word.toLowerCase() === w.toLowerCase() &&
                  (e.fr_word_index === idx || emphases.length === 1),
              );
              const active = matchIdx >= 0;
              const disabled = w.length < 3 && !active;
              if (disabled) return null;
              return (
                <Chip
                  key={`${w}-${idx}`}
                  label={
                    active
                      ? `${w} (+${emphases[matchIdx].target_vowel_stretch_ms}ms)`
                      : w
                  }
                  size="small"
                  color={active ? 'primary' : 'default'}
                  variant={active ? 'filled' : 'outlined'}
                  onClick={() => toggleWordEmphasis(w, idx)}
                  sx={{
                    height: 21,
                    fontSize: 11.5,
                    borderColor: active ? undefined : '#2a3140',
                  }}
                />
              );
            })}
          </Stack>

          {emphases.length > 0 && (
            <Stack direction="row" spacing={2} flexWrap="wrap" sx={{ mt: 1 }}>
              {emphases.map((em, i) => (
                <Stack key={`${em.fr_word}-${i}`} direction="row" spacing={1} alignItems="center">
                  <Typography variant="caption" color="primary" sx={{ fontWeight: 600 }}>
                    {em.fr_word}
                  </Typography>
                  <Slider
                    size="small"
                    min={30}
                    max={95}
                    step={5}
                    value={em.target_vowel_stretch_ms}
                    onChange={(_, v) => updateEmphasisStretch(i, v as number)}
                    sx={{ width: 90 }}
                  />
                  <Typography variant="caption" sx={{ fontFamily: 'monospace' }}>
                    +{em.target_vowel_stretch_ms}ms
                  </Typography>
                </Stack>
              ))}
            </Stack>
          )}
        </Box>
      )}

      {auditionError && (
        <Alert severity="error" variant="outlined" sx={{ mt: 1 }}>
          {auditionError}
        </Alert>
      )}

      {auditionResult && (
        <Stack
          direction={{ xs: 'column', sm: 'row' }}
          spacing={1}
          alignItems={{ xs: 'stretch', sm: 'center' }}
          sx={{ mt: 1.25, pt: 1, borderTop: '1px dashed #252b37' }}
        >
          <audio
            key={auditionResult.blobUrl}
            controls
            autoPlay
            src={auditionResult.blobUrl}
            style={{ height: 32, flexGrow: 1 }}
          />
          <Stack direction="row" spacing={0.5} alignItems="center" flexWrap="wrap">
            <Chip
              label={`${auditionResult.durationSecs.toFixed(1)}s · gen ${(auditionResult.wallMs / 1000).toFixed(1)}s · ${auditionResult.pitchSt >= 0 ? '+' : ''}${auditionResult.pitchSt.toFixed(1)}st · ${auditionResult.pace.toFixed(2)}x`}
              size="small"
              color="primary"
              variant="outlined"
              sx={{ fontFamily: 'monospace', height: 22 }}
            />
            <Tooltip title="Re-roll with fresh seed">
              <IconButton
                size="small"
                color="primary"
                disabled={auditioning}
                onClick={() => void handleAudition(auditionSeed + 37)}
              >
                <CasinoIcon fontSize="small" />
              </IconButton>
            </Tooltip>
            <Tooltip title="Dismiss audition player">
              <IconButton
                size="small"
                onClick={() => {
                  URL.revokeObjectURL(auditionResult.blobUrl);
                  setAuditionResult(null);
                }}
              >
                <CloseIcon fontSize="small" />
              </IconButton>
            </Tooltip>
          </Stack>
        </Stack>
      )}
    </Paper>
  );
};
