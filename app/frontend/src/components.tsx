import { AlertCircle, ArrowRight, ChevronDown, CircleHelp, LoaderCircle } from 'lucide-react'
import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import type { FormEvent, ReactNode, UIEvent } from 'react'
import { decimal, integer, modelNames, submit } from './api'
import type { Candidate, Correction, ModelId, Token, Tokenization } from './api'
import { useLanguage } from './language'

export const probes = ['I walked acress the street.', 'The farm has ten acress of land.']

export function PageHeading({ title, description, children }: { title: string; description: string; children?: ReactNode }) {
  const { t } = useLanguage()
  return <header className="page-heading"><div><h1>{t(title)}</h1><p>{t(description)}</p></div>{children}</header>
}

export function PanelHeading({ title, detail }: { title: string; detail?: string }) {
  const { t } = useLanguage()
  return <header className="panel-heading"><h2>{t(title)}</h2>{detail && <p>{t(detail)}</p>}</header>
}

export function Problem({ children, retry }: { children: ReactNode; retry?: () => void }) {
  const { t } = useLanguage()
  return <div role="alert" className="feedback error"><AlertCircle size={18} /><div>{typeof children === 'string' ? t(children) : children}</div>{retry && <button className="secondary compact" onClick={retry}>{t('Retry')}</button>}</div>
}

export function Empty({ title, detail }: { title: string; detail: string }) {
  const { t } = useLanguage()
  return <div className="empty"><strong>{t(title)}</strong><p>{t(detail)}</p></div>
}

export function Loading({ label = 'Loading' }: { label?: string }) {
  const { t } = useLanguage()
  return <span role="status" className="loading"><LoaderCircle size={17} className="spinner" />{t(label)}</span>
}

export function ModelLabel({ id }: { id: ModelId }) {
  return <span className={`model-label model-${id.toLowerCase()}`}>{id}</span>
}

export type InputPayload = { mode: 'word'; word: string } | { mode: 'context'; text: string; position: number }

type CorrectionFormProps = { onSubmit: (value: InputPayload) => void; onChange?: () => void; onCancel: () => void; busy: boolean;
  defaultMode?: 'word' | 'context'; actionLabel?: string; exampleLabel?: string; markSpelling?: boolean; children?: ReactNode }

function SpellingEditor({ value, marks, description, onChange }: {
  value: string
  marks: Token[]
  description?: string
  onChange: (text: string) => void
}) {
  const { t } = useLanguage()
  const input = useRef<HTMLTextAreaElement>(null)
  const overlay = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (input.current && overlay.current) overlay.current.scrollTop = input.current.scrollTop
  }, [value, marks.length])

  function syncScroll(event: UIEvent<HTMLTextAreaElement>) {
    if (overlay.current) overlay.current.scrollTop = event.currentTarget.scrollTop
  }

  const fragments: ReactNode[] = []
  let end = 0
  for (const mark of marks) {
    fragments.push(value.slice(end, mark.start),
      <span className="spelling-underline" key={mark.index}>{value.slice(mark.start, mark.end)}</span>)
    end = mark.end
  }
  fragments.push(value.slice(end), '\u200b')

  return <div className="sentence-editor" dir="ltr">
    <div aria-hidden="true" className="spelling-overlay" ref={overlay}>{fragments}</div>
    <textarea id="input-sentence" ref={input} value={value} maxLength={4000} onChange={e => onChange(e.target.value)}
      onScroll={syncScroll} rows={3} lang="en" spellCheck={false} placeholder={t('Enter an English sentence')}
      aria-describedby={description} />
  </div>
}

export function CorrectionForm({ onSubmit, onChange, onCancel, busy, defaultMode = 'context', actionLabel = 'Analyze selected token',
  exampleLabel = 'Example sentence', markSpelling = false, children }: CorrectionFormProps) {
  const { t } = useLanguage()
  const [mode, setMode] = useState(defaultMode)
  const [word, setWord] = useState('')
  const [text, setText] = useState(probes[1])
  const [tokenization, setTokenization] = useState<Tokenization | null>(null)
  const [position, setPosition] = useState<number | null>(null)
  const [tokenError, setTokenError] = useState<string | null>(null)
  const [tokenLoading, setTokenLoading] = useState(false)
  const [tokenRevision, setTokenRevision] = useState(0)
  const spellingHelp = useId()
  const suspectToken = useId()
  const tokens = tokenization?.tokens ?? []
  const unknown = new Set(markSpelling ? tokenization?.unknown_indices : undefined)
  const markedTokens = tokens.filter(token => unknown.has(token.index))

  useEffect(() => {
    if (mode !== 'context' || !text.trim()) return
    const controller = new AbortController()
    const tick = window.setTimeout(() => {
      setTokenLoading(true)
      submit<Tokenization>('/tokenize', { text }, controller.signal).then(result => {
        if (!controller.signal.aborted) { setTokenization(result); setTokenError(null) }
      }).catch((error: Error) => { if (!controller.signal.aborted) { setTokenization(null); setTokenError(error.message) } }).finally(() => {
        if (!controller.signal.aborted) setTokenLoading(false)
      })
    }, 140)
    return () => { window.clearTimeout(tick); controller.abort() }
  }, [mode, text, tokenRevision])

  function editText(value: string) {
    if (value === text) return
    setText(value); setTokenization(null); setTokenError(null); setTokenLoading(false); setPosition(null); onChange?.()
  }
  function chooseMode(value: 'word' | 'context') {
    if (value === mode) return
    setMode(value); setPosition(null); setTokenError(null); setTokenLoading(false); onChange?.()
  }
  function send(event: FormEvent) {
    event.preventDefault()
    if (busy) return
    if (mode === 'word' && word.trim()) onSubmit({ mode, word })
    if (mode === 'context' && position !== null && tokens[position]) onSubmit({ mode, text, position })
  }
  const enabled = mode === 'word' ? !!word.trim() : position !== null && !!tokens[position]
  return <form className="correction-form" onSubmit={send}>
    <div className="mode-tabs" aria-label={t('Correction mode')} role="group">
      <button type="button" aria-pressed={mode === 'context'} onClick={() => chooseMode('context')}>{t("Contextual sentence")}</button>
      <button type="button" aria-pressed={mode === 'word'} onClick={() => chooseMode('word')}>{t("Isolated word")}</button>
    </div>
    {mode === 'context' ? <>
      <div className="field-label"><label htmlFor="input-sentence">{t("English sentence")}</label><span dir="ltr">{text.length} / 4,000</span></div>
      {markSpelling
        ? <SpellingEditor value={text} marks={markedTokens} description={spellingHelp} onChange={editText} />
        : <textarea id="input-sentence" dir="ltr" lang="en" value={text} maxLength={4000} onChange={e => editText(e.target.value)} rows={3} spellCheck={false} placeholder={t('Enter an English sentence')} />}
      {markSpelling && <p className="spelling-help" id={spellingHelp}>
        {t("Red underlines mark words outside the model vocabulary. Select a word below for suggestions.")}
      </p>}
      <div className="examples"><span>{t(exampleLabel)}</span>{probes.map((probe, i) => <button type="button" className="text-button" key={probe} onClick={() => editText(probe)}>{t(i === 0 ? 'Street' : 'Farm')}</button>)}</div>
      <div className="token-area"><div className="field-label"><strong>{t("Select a token")}</strong><span>{tokens.length ? t('{count} selectable', { count: tokens.length }) : ''}</span></div>
        {markedTokens.length > 0 && <span className="sr-only" id={suspectToken}>{t("Possible misspelling")}</span>}
        {tokenError ? <Problem retry={() => { setTokenError(null); setTokenRevision(r => r + 1) }}>{tokenError}</Problem> :
          tokens.length ? <div className="token-list" dir="ltr" aria-label={t('Sentence tokens')}>{tokens.map(token => <button key={token.index} type="button" aria-pressed={position === token.index}
            aria-describedby={unknown.has(token.index) ? suspectToken : undefined}
            onClick={() => { setPosition(token.index); onChange?.() }}>
            {unknown.has(token.index) ? <span className="spelling-underline">{token.text}</span> : token.text}
          </button>)}</div> :
          tokenLoading || text.trim() ? <p className="token-hint">{t(tokenLoading ? 'Reading English tokens…' : 'Enter text with selectable English words.')}</p> : <p className="token-hint">{t("Tokens appear here as you enter a sentence.")}</p>}
      </div>
    </> : <>
      <div className="field-label"><label htmlFor="input-word">{t("Observed spelling")}</label></div>
      <input id="input-word" dir="ltr" lang="en" value={word} maxLength={128} onChange={e => { setWord(e.target.value); onChange?.() }} spellCheck={false} placeholder="teh" />
      <div className="examples"><span>{t("Try a spelling")}</span>{['teh', 'sentnce', 'acress'].map(value => <button type="button" className="text-button" key={value} onClick={() => { setWord(value); onChange?.() }}>{value}</button>)}</div>
    </>}
    {children}
    <div className="form-footer"><span>{t("Local model inference")}</span><div>
      {busy && <button type="button" className="secondary" onClick={onCancel}>{t("Cancel")}</button>}
      <button type="submit" className="primary" disabled={!enabled || busy}>{busy ? <Loading label="Analyzing" /> : <>{t(mode === 'word' && actionLabel === 'Analyze selected token' ? 'Analyze word' : actionLabel)}<ArrowRight className="direction-icon" size={17} /></>}</button>
    </div></div>
  </form>
}

export function Output({ result, onApply }: { result: Correction; onApply?: (word: string) => void }) {
  const { t } = useLanguage()
  if (!result.candidate_count) return <Empty title="No candidates found" detail="The active vocabulary returned no words within two edits for this token." />
  const rows = new Map(result.candidates.map(row => [row.word, row]))
  return <div className="output-body">
    <div className="result-meta"><span>{t('{count} candidates', { count: integer(result.candidate_count) })}</span><span>{t(result.lexical_cache_hit ? '{value} ms · lexical cache' : '{value} ms', { value: decimal(result.duration_ms, 1) })}</span></div>
    {result.selected_token && <div className="context-line" dir="ltr" aria-label={t('Context for token {index}', { index: result.selected_token.index+1 })}><span>{result.left_context}</span><mark>{result.observed}</mark><span>{result.right_context}</span><small className="token-ordinal">{t('Token {index}', { index: result.selected_token.index+1 })}</small></div>}
    {Object.entries(result.top3).map(([key, words]) => {
      const id = key as ModelId
      return <section className="ranking" key={id}><header><ModelLabel id={id} /><h3>{t(modelNames[id])}</h3></header>
        {words.length ? <ol>{words.map((word, index) => <li key={word}><span className="rank">{index+1}</span><strong dir="ltr">{word}</strong><span className="mono muted" dir="ltr">{decimal(rows.get(word)?.scores[id]?.log_score)}</span>
          {onApply && <button className="icon-button" aria-label={t('Apply {word} from {model}', { word, model: id })} title={t('Apply {word}', { word })} onClick={() => onApply(word)}><ArrowRight className="direction-icon" size={15} /></button>}
        </li>)}</ol> : <p className="token-hint">{t("No finite scores for this model.")}</p>}
      </section>
    })}
  </div>
}

export function Formulae({ candidate }: { candidate?: Candidate }) {
  return <div className="formulae" dir="ltr">
    <div><ModelLabel id="M0" /><span>log P(w)</span>{candidate && <strong>{decimal(candidate.log_prior)}</strong>}</div>
    <div><ModelLabel id="M1" /><span>log P(w) + log P(x | w)</span>{candidate && <strong>{decimal(candidate.scores.M1?.log_score)}</strong>}</div>
    <div><ModelLabel id="M2" /><span>M1 + λ [log P(w | left) + log P(right | w)]</span>{candidate && <strong>{decimal(candidate.scores.M2?.log_score)}</strong>}</div>
  </div>
}

export function ScoreNote() {
  const { t } = useLanguage()
  return <p className="score-note"><CircleHelp size={15} /> {t("Higher log scores rank first within a model. Scores have no calibrated confidence interpretation.")}</p>
}

export function Disclosure({ title, children }: { title: string; children: ReactNode }) {
  const { t } = useLanguage()
  return <details className="disclosure"><summary>{t(title)}<ChevronDown size={16} /></summary><div>{children}</div></details>
}
