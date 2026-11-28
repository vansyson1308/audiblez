# -*- coding: utf-8 -*-
"""
Second opinion on a finished narration (--review): every chunk is transcribed again with a stronger Whisper, the
transcript and the text are compared as readings (Japanese: kana from pyopenjtalk, after the same pronunciation
dictionary), and the doubtful chunks get alternative takes; the take that Whisper hears best replaces the cached one.

Why: the check made during synthesis uses a small Whisper on CPU, with a tolerance high enough not to regenerate a
chunk for every name it spells differently. In a 27-minute Japanese story it let through a take that skipped a whole
sentence (「生意気なこと言うな。」: 20% of the chunk) and a dozen misread words, all found by large-v3-turbo.

Cross-check (Japanese by default): a second, separately trained recognizer (kotoba-whisper) hears every chunk too.
One model alone mostly disagrees with the text where it spells a word its own way (郡山 written 氷山, a dialect
form made standard): a threshold on the error rate has to tolerate that, and lets through a misread word in a long
chunk (遠ざかって read えんざかって: 2.5% of the chunk). Where both models hear the same place differently, it
is almost always the narrator: such a chunk is doubtful whatever its error rate, and its takes are ranked first by
the number of these differences.

Takes are reproducible (the seed depends on the text): regenerating a chunk with the same seed gives the same audio.
Alternative takes use other seeds, are checked like any take, and are compared with the current one by the same
stronger Whisper; on a tie the current take stays. A chunk gets its alternative takes once (recorded in
review.json), so running the command again reviews only what changed.
"""
import difflib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile

from audiblez.audio import _normalize_for_cer, levenshtein, strip_whisper_hallucinations, without_long_vowels
from audiblez.normalize import normalize_text

DEFAULT_MODEL = 'large-v3-turbo'
DEFAULT_CROSS_MODELS = {'ja': 'kotoba-tech/kotoba-whisper-v2.0-faster'}  # --review-cross-model auto
DEFAULT_THRESHOLD = 0.03  # reading error rate from which a chunk gets alternative takes
DEFAULT_RETAKES = 4
SEED_STEP = 7_777_777  # alternative takes use seeds the synthesis never uses
# は / へ read as a particle or not: a guess of the reading converter, not something the narrator did
_PARTICLE_SPELLINGS = {('ワ', 'ハ'), ('ハ', 'ワ'), ('エ', 'ヘ'), ('ヘ', 'エ')}


def _readings(text, heard, language, lexicon=None):
    """The text that was read and a transcript, as comparable readings."""
    try:
        heard_text = normalize_text(heard, language, lexicon=lexicon)  # "1812" / 高円寺 written like the text
    except Exception:
        heard_text = heard
    ref, hyp = _normalize_for_cer(text, language), _normalize_for_cer(heard_text, language)
    if language == 'ja':  # vowel length is what Whisper hears least reliably (じゃけえ -> じゃけ, ねえ -> ね)
        ref, hyp = without_long_vowels(ref), without_long_vowels(hyp)
    return ref, hyp


def compare(text, heard, language, lexicon=None):
    """(error rate, [(kind, expected, heard)]) between the text that was read and a transcript, as readings."""
    ref, hyp = _readings(text, heard, language, lexicon)
    diffs = [(tag, ref[a0:a1], hyp[b0:b1]) for tag, a0, a1, b0, b1 in
             difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes() if tag != 'equal']
    return levenshtein(ref, hyp) / max(1, len(ref)), diffs


def _deviations(ref, hyp):
    """(start, end, heard) of each place of `ref` that `hyp` reads otherwise."""
    return [(a0, a1, hyp[b0:b1]) for tag, a0, a1, b0, b1 in
            difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
            if tag != 'equal' and (ref[a0:a1], hyp[b0:b1]) not in _PARTICLE_SPELLINGS]


def agreed_differences(text, heard, heard2, language, lexicon=None):
    """
    The places where two transcripts both differ from the text (touching or overlapping), as
    [expected, heard by the first, the reading around it]: most likely what the narrator said.
    """
    ref, hyp = _readings(text, heard, language, lexicon)
    _, hyp2 = _readings(text, heard2, language, lexicon)
    second = _deviations(ref, hyp2)
    out = []
    for a0, a1, h in _deviations(ref, hyp):
        if any(b0 <= a1 and a0 <= b1 for b0, b1, _ in second):
            out.append([ref[a0:a1], h, f'{ref[max(0, a0 - 6):a0]}[{ref[a0:a1] or "∅"}→{h or "∅"}]{ref[a1:a1 + 4]}'])
    return out


def _percent(x):
    """0.03 -> '3%', 0.025 -> '2.5%'."""
    return f'{x:.1%}'.replace('.0%', '%')


def _stamp(path):
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


def resolve_cross_model(name, language):
    """--review-cross-model: 'auto' -> the default of the language (or none), 'none' / '' -> none."""
    if name is None or str(name).lower() == 'auto':
        return DEFAULT_CROSS_MODELS.get((language or 'en')[:2])
    return None if str(name).lower() in ('', 'none', 'off') else name


class Review:
    def __init__(self, work_dir, cache, language, lexicon=None, model=DEFAULT_MODEL, threshold=DEFAULT_THRESHOLD,
                 retakes=DEFAULT_RETAKES, device='auto', seed=0, log=print, transcriber_factory=None,
                 cross_model=None, cross_factory=None):
        self.work_dir = Path(work_dir)
        self.cache = cache
        self.language = (language or 'en')[:2]
        self.lexicon = lexicon
        self.model = model or DEFAULT_MODEL
        self.cross_model = cross_model or None
        self.threshold = threshold
        self.retakes = max(0, int(retakes))
        self.device = device
        self.seed = seed
        self.log = log
        self.state_path = self.work_dir / 'review.json'
        self.state = json.loads(self.state_path.read_text(encoding='utf-8')) if self.state_path.is_file() else {}
        self._factory = transcriber_factory
        self._cross_factory = cross_factory

    # -- transcription -------------------------------------------------------------------------------------------
    def _transcriber(self):
        if self._factory is not None:
            return self._factory()
        from audiblez.audio import AsrVerifier
        return AsrVerifier(self.language, model_size=self.model, device=self.device, log=self.log)

    def _cross_transcriber(self):
        if self._cross_factory is not None:
            return self._cross_factory()
        from audiblez.audio import AsrVerifier
        return AsrVerifier(self.language, model_size=self.cross_model, device=self.device, log=self.log)

    @staticmethod
    def _hear(asr, path, text):
        wav, sr = soundfile.read(str(path), dtype='float32')
        return strip_whisper_hallucinations(asr.transcribe(wav, sr), text), len(wav) / sr

    def _score(self, asr, path, text):
        heard, seconds = self._hear(asr, path, text)
        cer, diffs = compare(text, heard, self.language, self.lexicon)
        return dict(cer=round(cer, 4), heard=heard, diffs=diffs, seconds=round(seconds, 2))

    def _cross_score(self, asr2, path, text, score):
        """Adds the second transcript of a take and the differences both models hear to its score."""
        score['heard2'] = self._hear(asr2, path, text)[0]
        score['agreed'] = agreed_differences(text, score['heard'], score['heard2'], self.language, self.lexicon)
        return score

    def _doubtful(self, r):
        return r['cer'] >= self.threshold or bool(r.get('agreed'))

    def _rank(self, r):
        """Lower is better: differences heard by both models first, then the reading error rate."""
        return (len(r.get('agreed') or []), r['cer']) if self.cross_model else (0, r['cer'])

    def _save(self):
        tmp = self.state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding='utf-8')
        tmp.replace(self.state_path)

    def key(self, text):
        from audiblez.core import chunk_key
        return chunk_key(self.cache.fingerprint, text)

    # -- main entry ------------------------------------------------------------------------------------------------
    def run(self, labelled_texts, make_synth=None):
        """
        labelled_texts: [(chapter label, text)] of the book. make_synth(): a fresh (engine, Synthesizer) for the
        alternative takes (None: report only). Returns a summary dict.
        """
        from audiblez.core import free_accelerator_memory
        seen, items = set(), []
        for label, text in labelled_texts:
            if text not in seen:
                seen.add(text)
                items.append((label, text))
        todo = [(label, t) for label, t in items
                if self.state.get(self.key(t), {}).get('stamp') != _stamp(self.cache.path(t))]
        for label, t in items:  # heard before: compared again (the dictionary may have changed), not transcribed
            r = self.state.get(self.key(t))
            if r and r.get('stamp') == _stamp(self.cache.path(t)) and 'heard' in r:
                cer, r['diffs'] = compare(t, r['heard'], self.language, self.lexicon)
                r['cer'] = round(cer, 4)
        t0 = time.time()
        if todo:
            self.log(f'\nReview: transcribing {len(todo)} chunks with Whisper {self.model}...')
            asr = self._transcriber()
            for n, (label, t) in enumerate(todo, start=1):
                k = self.key(t)
                prev = self.state.get(k, {})
                self.state[k] = dict(self._score(asr, self.cache.path(t), t), text=t, chapter=label,
                                     stamp=_stamp(self.cache.path(t)), retaken=prev.get('retaken', False))
                if n % 20 == 0 or n == len(todo):
                    self._save()
                    self.log(f'  {n}/{len(todo)} chunks ({time.time() - t0:.0f}s)')
            del asr
            free_accelerator_memory()
        if self.cross_model:
            self._cross_check(items)
        else:  # a cross-check of an earlier run does not count when it is turned off
            for _, t in items:
                self.state[self.key(t)].pop('agreed', None)
        suspects = [(label, t) for label, t in items
                    if self._doubtful(self.state[self.key(t)]) and not self.state[self.key(t)].get('retaken')]
        replaced = []
        if suspects and self.retakes and make_synth is not None:
            replaced = self._retake(suspects, make_synth)
        self._clear_overruled_failures(items)
        self._save()
        return self._report(items, replaced)

    def _cross_check(self, items):
        """Second transcript of every chunk not heard yet by the cross-check model; agreed differences of all."""
        from audiblez.core import free_accelerator_memory
        todo = [(label, t) for label, t in items
                if self.state[self.key(t)].get('stamp2') != self.state[self.key(t)]['stamp']]
        t0 = time.time()
        if todo:
            self.log(f'Review: cross-checking {len(todo)} chunks with {self.cross_model}...')
            asr2 = self._cross_transcriber()
            for n, (label, t) in enumerate(todo, start=1):
                r = self.state[self.key(t)]
                r['heard2'], r['stamp2'] = self._hear(asr2, self.cache.path(t), t)[0], r['stamp']
                if n % 20 == 0 or n == len(todo):
                    self._save()
                    self.log(f'  {n}/{len(todo)} chunks ({time.time() - t0:.0f}s)')
            del asr2
            free_accelerator_memory()
        for _, t in items:
            r = self.state[self.key(t)]
            r['agreed'] = agreed_differences(t, r['heard'], r['heard2'], self.language, self.lexicon)

    def _clear_overruled_failures(self, items):
        """
        A chunk that failed only the transcription checks of the small Whisper (mismatch, missing ending) and that
        the stronger one hears well is not a failure: it leaves the QA report. Other failures (voice, speed...) stay.
        """
        from audiblez.core import append_failed, load_failed
        failed = load_failed(self.cache.cache_dir)
        for _, t in items:
            k = self.key(t)
            entry = failed.get(k)
            if not entry or self._doubtful(self.state[k]):
                continue
            reasons = entry.get('reasons') or []
            if reasons and all(r.startswith(('ASR mismatch', 'end of the sentence missing')) for r in reasons):
                append_failed(self.cache.cache_dir / 'qa_failed.jsonl', dict(key=k, ok=True))

    def _retake(self, suspects, make_synth):
        from audiblez.core import free_accelerator_memory
        takes_dir = self.work_dir / 'review_takes'
        takes_dir.mkdir(exist_ok=True)
        why = f'reading error rate >= {_percent(self.threshold)}' + (
            ', or a difference both models hear' if self.cross_model else '')
        self.log(f'Review: {len(suspects)} doubtful chunks ({why}): {self.retakes} alternative takes each...')
        engine, synth = make_synth()
        if not getattr(engine, 'stochastic', False):
            self.log('Review: this engine always gives the same take; no alternatives to compare.')
            return []
        batch = max(1, min(self.retakes, getattr(synth.settings, 'batch_size', 0) or 1))
        takes = {}
        for i, (label, t) in enumerate(suspects, start=1):
            k = self.key(t)
            files, attempt = [], 0
            while len(files) < self.retakes and attempt < 2 * self.retakes:
                n = min(batch, self.retakes - len(files))
                seed = self.seed + int(k[:8], 16) + SEED_STEP * (attempt + 1)
                attempt += n
                for wav in engine.synthesize([t] * n, seed=seed):
                    cleaned, qa = synth.evaluate(wav, t)
                    if qa.ok and len(cleaned):
                        f = takes_dir / f'{k}_{len(files)}.flac'
                        soundfile.write(str(f), cleaned, engine.sample_rate, subtype='PCM_16', format='FLAC')
                        files.append(f)
            takes[k] = files
            self.log(f'  {i}/{len(suspects)}: {len(files)} takes for "{t[:40]}…"')
        del engine, synth
        free_accelerator_memory()
        scores = {}  # one model in memory at a time: every take with the first, then with the cross-check model
        asr = self._transcriber()
        for _, t in suspects:
            for f in takes.get(self.key(t), []):
                scores[f] = self._score(asr, f, t)
        del asr
        free_accelerator_memory()
        if self.cross_model and scores:
            asr2 = self._cross_transcriber()
            for _, t in suspects:
                for f in takes.get(self.key(t), []):
                    self._cross_score(asr2, f, t, scores[f])
            del asr2
            free_accelerator_memory()
        replaced = []
        for label, t in suspects:
            k = self.key(t)
            current = self.state[k]
            best, best_file = current, None
            for f in takes.get(k, []):
                if self._rank(scores[f]) < self._rank(best):
                    best, best_file = scores[f], f
            if best_file is not None:
                dst = self.cache.path(t)
                tmp = dst.with_suffix('.tmp.flac')
                shutil.copyfile(best_file, tmp)
                tmp.replace(dst)
                replaced.append((t, current['cer'], best['cer']))
                from audiblez.core import append_failed
                append_failed(self.cache.cache_dir / 'qa_failed.jsonl', dict(key=k, ok=True))
                before = dict(cer=current['cer'], heard=current['heard'])
                if 'agreed' in current:
                    before['agreed'] = current['agreed']
                self.state[k] = dict(best, text=t, chapter=label, stamp=_stamp(dst), retaken=True, before=before)
                if 'heard2' in best:
                    self.state[k]['stamp2'] = self.state[k]['stamp']
            else:
                self.state[k]['retaken'] = True
        shutil.rmtree(takes_dir, ignore_errors=True)
        return replaced

    def _report(self, items, replaced):
        rows = [self.state[self.key(t)] for _, t in items]
        cers = [r['cer'] for r in rows]
        lines = [f'Review with Whisper {self.model}: {len(rows)} chunks, mean reading error rate '
                 f'{np.mean(cers) if cers else 0:.2%}, {sum(c == 0 for c in cers)} heard exactly.',
                 'Differences can be the narrator (a misread word: add a --lexicon rule, or delete the chunk from the '
                 'cache to regenerate it) or Whisper (a name written with other kanji, a dialect form).', '']
        agreed = [(r, d) for r in rows for d in r.get('agreed') or []]
        if self.cross_model:
            lines.append(f'Cross-check with {self.cross_model}: {len(agreed)} differences both models hear at the '
                         'same place' + (' (most likely the narrator: a --lexicon rule, often the word in kana, kanji '
                                         'or katakana, fixes them):' if agreed else '.'))
            lines += [f'  [{r["chapter"]}] {d[2]}    {self.key(r["text"])}.flac' for r, d in agreed]
            lines.append('')
        if replaced:
            lines.append(f'{len(replaced)} chunks replaced by a better take:')
            lines += [f'  {before:.1%} -> {after:.1%}  {t[:70]}' for t, before, after in replaced]
            lines.append('')
        for r in sorted(rows, key=lambda r: (-len(r.get('agreed') or []), -r['cer'])):
            if not r['diffs']:
                continue
            lines.append(f'[{r["chapter"]}] {r["cer"]:.1%} ({r["seconds"]}s) {self.key(r["text"])}.flac')
            lines.append(f'  text : {r["text"]}')
            lines.append(f'  heard: {r["heard"]}')
            if 'heard2' in r:
                lines.append(f'  cross: {r["heard2"]}')
            lines.append('  ' + '  '.join(f'{a or "∅"}→{b or "∅"}' for _, a, b in r['diffs']))
            lines.append('')
        path = self.work_dir / 'review.txt'
        path.write_text('\n'.join(lines), encoding='utf-8')
        doubtful = sum(self._doubtful(r) for r in rows)
        still = f'{doubtful} still at {_percent(self.threshold)} or more' + (
            f' or with a difference both models hear ({len(agreed)} such differences)' if self.cross_model else '')
        self.log(f'Review: mean reading error rate {np.mean(cers) if cers else 0:.2%}; {len(replaced)} chunks replaced '
                 f'by a better take; {still}. Details: {path}')
        return dict(chunks=len(rows), mean_cer=float(np.mean(cers)) if cers else 0.0, replaced=replaced,
                    doubtful=doubtful, agreed=len(agreed), report=path)
