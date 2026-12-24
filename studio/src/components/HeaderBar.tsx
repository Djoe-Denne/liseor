import React from 'react';
import {
  AppBar,
  Box,
  Button,
  Chip,
  FormControl,
  MenuItem,
  Select,
  Stack,
  Toolbar,
  Tooltip,
  Typography,
} from '@mui/material';
import DownloadIcon from '@mui/icons-material/Download';
import RefreshIcon from '@mui/icons-material/Refresh';
import GraphicEqIcon from '@mui/icons-material/GraphicEq';
import MemoryIcon from '@mui/icons-material/Memory';
import type { ReadingStyle, SessionSnapshot } from '../types/liseor';

interface HeaderBarProps {
  session: SessionSnapshot;
  style: ReadingStyle;
  onStyleChange: (style: ReadingStyle) => void;
  onReload: () => void;
  onExportPatch: () => void;
  onUnloadGpu: () => void;
  busy?: boolean;
}

const STYLE_OPTIONS: { value: ReadingStyle; label: string }[] = [
  { value: 'neutral', label: 'Neutral' },
  { value: 'literary', label: 'Literary' },
  { value: 'theatrical', label: 'Theatrical' },
  { value: 'faithful', label: 'Faithful' },
];

export const HeaderBar: React.FC<HeaderBarProps> = ({
  session,
  style,
  onStyleChange,
  onReload,
  onExportPatch,
  onUnloadGpu,
  busy = false,
}) => {
  const bookTitle = session.cast_bible?.book_title || 'Untitled Book';
  const charCount = session.cast_bible?.characters.length ?? 0;
  const nodeCount = session.dag?.nodes.length ?? 0;
  const reviewCount =
    session.dag?.nodes.filter((n) => n.needs_llm_escalation).length ?? 0;
  const blockCount = session.blocks_preview.length;

  return (
    <AppBar
      position="sticky"
      color="default"
      elevation={0}
      sx={{
        bgcolor: '#12161d',
        borderBottom: '1px solid #252b37',
      }}
    >
      <Toolbar variant="dense" sx={{ gap: 2, minHeight: 52, flexWrap: 'wrap', py: 0.5 }}>
        <Stack direction="row" alignItems="center" spacing={1}>
          <GraphicEqIcon color="primary" fontSize="small" />
          <Typography variant="subtitle1" sx={{ fontWeight: 700, letterSpacing: '-0.01em' }}>
            Liseor Studio
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mx: 0.5 }}>
            /
          </Typography>
          <Typography variant="body2" sx={{ fontWeight: 500 }}>
            {bookTitle}
          </Typography>
          <Chip
            label={`Ch. ${session.meta.chapter_index}`}
            variant="outlined"
            size="small"
            sx={{ borderColor: '#353e4f', color: 'text.secondary', height: 22 }}
          />
        </Stack>

        <Stack direction="row" spacing={1} alignItems="center" sx={{ flexWrap: 'wrap' }}>
          <Chip
            label={`${charCount} cast`}
            size="small"
            sx={{ bgcolor: '#1c222d', height: 22 }}
          />
          {nodeCount > 0 && (
            <Chip
              label={`${nodeCount} nodes`}
              size="small"
              sx={{ bgcolor: '#1c222d', height: 22 }}
            />
          )}
          {reviewCount > 0 && (
            <Chip
              label={`${reviewCount} to review`}
              size="small"
              color="warning"
              variant="outlined"
              sx={{ height: 22 }}
            />
          )}
          {blockCount > 0 && (
            <Chip
              label={`${blockCount} blocks`}
              size="small"
              sx={{ bgcolor: '#1c222d', height: 22 }}
            />
          )}
          {session.meta.has_audio && (
            <Chip
              label={`Ref audio ${Math.round(session.meta.audio_duration_secs ?? 0)}s`}
              size="small"
              color="secondary"
              variant="outlined"
              sx={{ height: 22 }}
            />
          )}
          {session.meta.audition_available && (
            <Chip
              icon={<MemoryIcon sx={{ fontSize: '14px !important' }} />}
              label={session.meta.audition_loaded ? 'TTS Warm (GPU)' : 'TTS Ready (Lazy)'}
              size="small"
              color={session.meta.audition_loaded ? 'primary' : 'default'}
              variant="outlined"
              onDelete={session.meta.audition_loaded ? onUnloadGpu : undefined}
              deleteIcon={
                session.meta.audition_loaded ? (
                  <Tooltip title="Unload TTS model from GPU to free VRAM">
                    <Typography component="span" sx={{ fontSize: 10, px: 0.5, fontWeight: 700 }}>
                      FREE
                    </Typography>
                  </Tooltip>
                ) : undefined
              }
              sx={{ height: 22 }}
            />
          )}
        </Stack>

        <Box sx={{ flexGrow: 1 }} />

        <Stack direction="row" spacing={1} alignItems="center">
          <FormControl size="small" sx={{ minWidth: 120 }}>
            <Select
              value={style}
              onChange={(e) => onStyleChange(e.target.value as ReadingStyle)}
              disabled={busy}
              aria-label="Reading style"
              sx={{ fontSize: 12.5, height: 30 }}
            >
              {STYLE_OPTIONS.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>
                  Style: {opt.label}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <Tooltip title="Export all edits from this session as a portable ReviewPatch JSON">
            <Button
              variant="outlined"
              color="primary"
              startIcon={<DownloadIcon fontSize="small" />}
              onClick={onExportPatch}
              disabled={busy}
            >
              Export Patch
            </Button>
          </Tooltip>

          <Tooltip title="Reload Cast Bible and DAG from disk">
            <Button
              variant="outlined"
              color="inherit"
              startIcon={<RefreshIcon fontSize="small" />}
              onClick={onReload}
              disabled={busy}
              sx={{ borderColor: '#303847' }}
            >
              Reload
            </Button>
          </Tooltip>
        </Stack>
      </Toolbar>
    </AppBar>
  );
};
