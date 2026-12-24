import React, { useMemo, useState } from 'react';
import {
  Alert,
  Button,
  Checkbox,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControl,
  InputLabel,
  List,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  MenuItem,
  Select,
  Stack,
  Typography,
} from '@mui/material';
import MergeTypeIcon from '@mui/icons-material/MergeType';
import type { CharacterSheet, ChapterDag } from '../types/liseor';

interface MergeDialogProps {
  open: boolean;
  characters: CharacterSheet[];
  dag: ChapterDag | null;
  initialTargetId?: string;
  onClose: () => void;
  onConfirm: (sourceIds: string[], targetId: string) => Promise<void>;
}

export const MergeDialog: React.FC<MergeDialogProps> = ({
  open,
  characters,
  dag,
  initialTargetId,
  onClose,
  onConfirm,
}) => {
  const [targetId, setTargetId] = useState<string>(
    initialTargetId || characters[0]?.character_id || '',
  );
  const [selectedSources, setSelectedSources] = useState<string[]>([]);
  const [submitting, setSubmitting] = useState(false);

  React.useEffect(() => {
    if (open) {
      setTargetId(initialTargetId || characters[0]?.character_id || '');
      setSelectedSources([]);
    }
  }, [open, initialTargetId, characters]);

  const speakerCounts = useMemo(() => {
    const counts = new Map<string, number>();
    if (dag) {
      for (const n of dag.nodes) {
        counts.set(n.speaker_id, (counts.get(n.speaker_id) ?? 0) + 1);
      }
    }
    return counts;
  }, [dag]);

  const affectedNodes = useMemo(() => {
    const set = new Set(selectedSources);
    if (!dag || set.size === 0) return 0;
    return dag.nodes.filter(
      (n) => set.has(n.speaker_id) || (n.addressee_id != null && set.has(n.addressee_id)),
    ).length;
  }, [dag, selectedSources]);

  const toggleSource = (cid: string) => {
    setSelectedSources((prev) =>
      prev.includes(cid) ? prev.filter((id) => id !== cid) : [...prev, cid],
    );
  };

  const handleConfirm = async () => {
    if (!targetId || selectedSources.length === 0) return;
    setSubmitting(true);
    try {
      await onConfirm(selectedSources, targetId);
      onClose();
    } finally {
      setSubmitting(false);
    }
  };

  const candidateSources = characters.filter((c) => c.character_id !== targetId);

  return (
    <Dialog open={open} onClose={submitting ? undefined : onClose} maxWidth="sm" fullWidth>
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <MergeTypeIcon color="primary" fontSize="small" />
        Merge Duplicate Characters
      </DialogTitle>
      <DialogContent dividers>
        <Stack spacing={2}>
          <Typography variant="body2" color="text.secondary">
            Consolidate role aliases or duplicate extractions into one canonical character.
            Aliases, evidence quotes, chapter arcs, and every matching chapter DAG speaker
            attribution are updated atomically.
          </Typography>

          <FormControl fullWidth size="small">
            <InputLabel id="merge-target-label">Canonical target character (keep)</InputLabel>
            <Select
              labelId="merge-target-label"
              label="Canonical target character (keep)"
              value={targetId}
              onChange={(e) => {
                const next = e.target.value;
                setTargetId(next);
                setSelectedSources((prev) => prev.filter((id) => id !== next));
              }}
            >
              {characters.map((c) => (
                <MenuItem key={c.character_id} value={c.character_id}>
                  {c.canonical_name} ({c.character_id}) — {speakerCounts.get(c.character_id) ?? 0}{' '}
                  nodes
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <Typography variant="subtitle2" color="text.secondary">
            Duplicate entries to merge into target
          </Typography>
          <List
            dense
            sx={{
              maxHeight: 240,
              overflowY: 'auto',
              border: '1px solid #252b37',
              borderRadius: 1,
              bgcolor: '#11141b',
            }}
          >
            {candidateSources.map((c) => {
              const checked = selectedSources.includes(c.character_id);
              const count = speakerCounts.get(c.character_id) ?? 0;
              return (
                <ListItemButton key={c.character_id} onClick={() => toggleSource(c.character_id)}>
                  <ListItemIcon sx={{ minWidth: 34 }}>
                    <Checkbox edge="start" checked={checked} size="small" disableRipple />
                  </ListItemIcon>
                  <ListItemText
                    primary={`${c.canonical_name} (${c.character_id})`}
                    secondary={`${count} DAG nodes · ${(c.aliases ?? []).length} aliases`}
                  />
                </ListItemButton>
              );
            })}
          </List>

          {selectedSources.length > 0 && (
            <Alert severity="info" variant="outlined">
              Merging <strong>{selectedSources.length}</strong> entry(ies) into{' '}
              <strong>{targetId}</strong> will rewrite <strong>{affectedNodes}</strong> node
              attribution(s) in the active chapter DAG.
            </Alert>
          )}
        </Stack>
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={submitting} color="inherit">
          Cancel
        </Button>
        <Button
          onClick={handleConfirm}
          variant="contained"
          disabled={submitting || !targetId || selectedSources.length === 0}
        >
          {submitting ? 'Merging…' : `Merge (${selectedSources.length})`}
        </Button>
      </DialogActions>
    </Dialog>
  );
};
