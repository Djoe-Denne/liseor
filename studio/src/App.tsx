import React, { useCallback, useEffect, useState } from 'react';
import {
  Alert,
  Box,
  CircularProgress,
  Container,
  Snackbar,
  Tab,
  Tabs,
} from '@mui/material';
import PeopleOutlineIcon from '@mui/icons-material/PeopleOutline';
import SubtitlesOutlinedIcon from '@mui/icons-material/SubtitlesOutlined';
import ViewAgendaOutlinedIcon from '@mui/icons-material/ViewAgendaOutlined';
import {
  createCharacter,
  deleteCharacter,
  exportReviewPatch,
  fetchBlocksPreview,
  fetchSession,
  mergeCharacters,
  patchDagNode,
  unloadAuditionGpu,
  updateCharacter,
} from './api/client';
import type {
  CharacterSheet,
  NodeReviewPatch,
  ReadingStyle,
  SessionSnapshot,
  VocalSheet,
} from './types/liseor';
import { HeaderBar } from './components/HeaderBar';
import { CastBibleView } from './components/CastBibleView';
import { ScriptDirectorView } from './components/ScriptDirectorView';
import { BlocksPreviewView } from './components/BlocksPreviewView';

export const App: React.FC = () => {
  const [session, setSession] = useState<SessionSnapshot | null>(null);
  const [style, setStyle] = useState<ReadingStyle>('theatrical');
  const [tab, setTab] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<{ severity: 'success' | 'error'; message: string } | null>(
    null,
  );

  const loadSession = useCallback(async (styleOverride?: ReadingStyle) => {
    setLoading(true);
    setError(null);
    try {
      const snap = await fetchSession(styleOverride);
      setSession(snap);
      setStyle(snap.meta.style);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSession();
  }, [loadSession]);

  const handleStyleChange = async (nextStyle: ReadingStyle) => {
    setStyle(nextStyle);
    setBusy(true);
    try {
      const res = await fetchBlocksPreview(nextStyle);
      setSession((prev) =>
        prev
          ? {
              ...prev,
              meta: { ...prev.meta, style: res.style },
              blocks_preview: res.blocks,
            }
          : prev,
      );
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateCharacter = async (character: CharacterSheet, vocal: VocalSheet) => {
    setBusy(true);
    try {
      const res = await updateCharacter(character, vocal);
      setSession((prev) =>
        prev
          ? {
              ...prev,
              cast_bible: res.cast_bible,
              blocks_preview: res.blocks_preview,
            }
          : prev,
      );
      setToast({ severity: 'success', message: `Saved "${character.canonical_name}".` });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
      throw err;
    } finally {
      setBusy(false);
    }
  };

  const handleCreateCharacter = async (character: CharacterSheet, vocal: VocalSheet) => {
    setBusy(true);
    try {
      const res = await createCharacter(character, vocal);
      setSession((prev) =>
        prev
          ? {
              ...prev,
              cast_bible: res.cast_bible,
              blocks_preview: res.blocks_preview,
            }
          : prev,
      );
      setToast({ severity: 'success', message: `Created "${character.canonical_name}".` });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
      throw err;
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteCharacter = async (characterId: string) => {
    setBusy(true);
    try {
      const res = await deleteCharacter(characterId);
      setSession((prev) =>
        prev
          ? {
              ...prev,
              cast_bible: res.cast_bible,
              blocks_preview: res.blocks_preview,
            }
          : prev,
      );
      setToast({ severity: 'success', message: `Deleted "${characterId}".` });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
      throw err;
    } finally {
      setBusy(false);
    }
  };

  const handleMergeCharacters = async (sourceIds: string[], targetId: string) => {
    setBusy(true);
    try {
      const res = await mergeCharacters(sourceIds, targetId);
      setSession((prev) =>
        prev
          ? {
              ...prev,
              cast_bible: res.cast_bible,
              dag: res.dag ?? prev.dag,
              blocks_preview: res.blocks_preview,
            }
          : prev,
      );
      setToast({
        severity: 'success',
        message: `Merged ${res.summary.merged_source_ids.length} into "${targetId}" (${res.summary.dag_nodes_rewritten} nodes updated).`,
      });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
      throw err;
    } finally {
      setBusy(false);
    }
  };

  const handleSaveNode = async (patch: NodeReviewPatch) => {
    try {
      const res = await patchDagNode(patch);
      setSession((prev) => {
        if (!prev || !prev.dag) return prev;
        return {
          ...prev,
          dag: {
            ...prev.dag,
            stats: res.stats,
            nodes: prev.dag.nodes.map((n) => (n.node_id === res.node.node_id ? res.node : n)),
          },
          blocks_preview: res.blocks_preview,
        };
      });
      setToast({ severity: 'success', message: `Saved node #${patch.node_id}.` });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
      throw err;
    }
  };

  const handleExportPatch = async () => {
    try {
      const patchObj = await exportReviewPatch();
      const blob = new Blob([JSON.stringify(patchObj, null, 2)], {
        type: 'application/json',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `liseor_review_patch_ch${session?.meta.chapter_index ?? 1}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setToast({ severity: 'success', message: 'Exported portable ReviewPatch JSON.' });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
    }
  };

  const handleAuditionComplete = useCallback(() => {
    setSession((prev) =>
      prev && !prev.meta.audition_loaded
        ? { ...prev, meta: { ...prev.meta, audition_loaded: true } }
        : prev,
    );
  }, []);

  const handleUnloadGpu = async () => {
    try {
      await unloadAuditionGpu();
      setSession((prev) =>
        prev ? { ...prev, meta: { ...prev.meta, audition_loaded: false } } : prev,
      );
      setToast({ severity: 'success', message: 'Unloaded TTS engine from GPU VRAM.' });
    } catch (err) {
      setToast({ severity: 'error', message: String(err) });
    }
  };

  if (loading && !session) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: '100vh' }}>
        <CircularProgress size={32} />
      </Box>
    );
  }

  if (error || !session) {
    return (
      <Container maxWidth="sm" sx={{ py: 6 }}>
        <Alert severity="error" variant="outlined">
          Failed to connect to Liseor Studio API: {error ?? 'empty session'}
        </Alert>
      </Container>
    );
  }

  return (
    <Box sx={{ minHeight: '100vh', bgcolor: 'background.default', pb: 4 }}>
      <HeaderBar
        session={session}
        style={style}
        onStyleChange={handleStyleChange}
        onReload={() => void loadSession(style)}
        onExportPatch={() => void handleExportPatch()}
        onUnloadGpu={() => void handleUnloadGpu()}
        busy={busy}
      />

      <Box sx={{ borderBottom: '1px solid #252b37', bgcolor: '#131720' }}>
        <Container maxWidth="xl">
          <Tabs
            value={tab}
            onChange={(_, v: number) => setTab(v)}
            textColor="primary"
            indicatorColor="primary"
            sx={{ minHeight: 42 }}
          >
            <Tab
              icon={<PeopleOutlineIcon fontSize="small" />}
              iconPosition="start"
              label={`Cast Bible & Arcs (${session.cast_bible?.characters.length ?? 0})`}
              sx={{ minHeight: 42, textTransform: 'none' }}
            />
            <Tab
              icon={<SubtitlesOutlinedIcon fontSize="small" />}
              iconPosition="start"
              label={`Chapter Script (${session.dag?.nodes.length ?? 0})`}
              sx={{ minHeight: 42, textTransform: 'none' }}
            />
            <Tab
              icon={<ViewAgendaOutlinedIcon fontSize="small" />}
              iconPosition="start"
              label={`Compiled Blocks (${session.blocks_preview.length})`}
              sx={{ minHeight: 42, textTransform: 'none' }}
            />
          </Tabs>
        </Container>
      </Box>

      <Container maxWidth="xl" sx={{ pt: 2.5 }}>
        {tab === 0 && (
          <CastBibleView
            castBible={session.cast_bible}
            dag={session.dag}
            chapterIndex={session.meta.chapter_index}
            hasAudio={session.meta.has_audio}
            auditionAvailable={session.meta.audition_available}
            style={style}
            busy={busy}
            onUpdateCharacter={handleUpdateCharacter}
            onCreateCharacter={handleCreateCharacter}
            onDeleteCharacter={handleDeleteCharacter}
            onMergeCharacters={handleMergeCharacters}
            onAuditionComplete={handleAuditionComplete}
          />
        )}
        {tab === 1 && (
          <ScriptDirectorView
            dag={session.dag}
            castBible={session.cast_bible}
            hasAudio={session.meta.has_audio}
            auditionAvailable={session.meta.audition_available}
            style={style}
            onSaveNode={handleSaveNode}
            onAuditionComplete={handleAuditionComplete}
          />
        )}
        {tab === 2 && (
          <BlocksPreviewView
            blocks={session.blocks_preview}
            style={style}
            auditionAvailable={session.meta.audition_available}
            onAuditionComplete={handleAuditionComplete}
          />
        )}
      </Container>

      <Snackbar
        open={toast != null}
        autoHideDuration={3200}
        onClose={() => setToast(null)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      >
        {toast ? (
          <Alert severity={toast.severity} variant="filled" onClose={() => setToast(null)}>
            {toast.message}
          </Alert>
        ) : undefined}
      </Snackbar>
    </Box>
  );
};
