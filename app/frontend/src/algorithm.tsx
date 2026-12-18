import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, GitBranch, FlaskConical, Play } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { decimal, modelNames, probability, submit } from './api'
import type { Correction, Explanation, ModelId } from './api'
import { CorrectionForm, Empty, Formulae, Loading, PageHeading, PanelHeading, Problem, ScoreNote } from './components'
import { useAction } from './hooks'
import { useLanguage } from './language'

const examples = [
  { label: 'Insertion', source: 'speling', target: 'spelling' },
  { label: 'Deletion', source: 'lettter', target: 'letter' },
  { label: 'Substitution', source: 'bet', target: 'bat' },
  { label: 'Adjacent transposition', source: 'teh', target: 'the' },
  { label: 'Unrestricted DL', source: 'ca', target: 'abc' },
]

function EditPanel() {
  const { t } = useLanguage()
  const action = useAction<Explanation>()
  const [source,setSource] = useState('ca')
  const [target,setTarget] = useState('abc')
  const [step,setStep] = useState(0)
  const [playing,setPlaying] = useState(false)
  const reduced = useReducedMotion()
  const explanation = action.value
  const steps = explanation?.steps ?? []

  useEffect(() => {
    if (!playing || step >= steps.length) return
    const timer = window.setTimeout(() => {
      if (step + 1 === steps.length) setPlaying(false)
      setStep(index => index + 1)
    }, 780)
    return () => window.clearTimeout(timer)
  }, [playing, step, steps.length])

  function inspect(before: string, after: string) {
    setPlaying(false); setStep(0)
    void action.run(signal => submit('/explain', { source: before, target: after }, signal))
  }
  const frame = step ? steps[step-1] : null
  const visible = frame?.after ?? explanation?.source ?? ''

  return <div className="work-grid algorithm-grid">
    <section className="panel"><PanelHeading title="Edit path" detail="Inspect a shortest replayable script within two edits." />
      <div className="panel-padding"><div className="example-pills">{examples.map(example => <button key={example.label} className="secondary compact" onClick={() => {setSource(example.source);setTarget(example.target);inspect(example.source,example.target)}}>{t(example.label)}</button>)}</div>
        <form onSubmit={event => {event.preventDefault();inspect(source,target)}}><div className="edit-inputs"><label>{t("Source")}<input dir="ltr" value={source} maxLength={24} spellCheck={false} onChange={e => {setSource(e.target.value);action.cancel(true);setPlaying(false);setStep(0)}}/></label>
          <label>{t("Target")}<input dir="ltr" value={target} maxLength={24} spellCheck={false} onChange={e => {setTarget(e.target.value);action.cancel(true);setPlaying(false);setStep(0)}}/></label></div>
          <button className="primary" disabled={action.busy} type="submit">{action.busy ? <Loading label="Computing path"/> : t('Compute distance')}</button></form>
        {action.error && <Problem>{action.error}</Problem>}
        {explanation && <div className="edit-output"><div className="field-label"><strong>{t("Exact unrestricted distance")}</strong><span className="score-number">{explanation.distance}</span></div>
          {explanation.steps === null ? <p className="note muted">{t("The matrix gives the exact distance. The archived alignment helper produces scripts through two edits, so no path is animated for this pair.")}</p> : <>
            <AnimatePresence mode="wait"><motion.div className="edit-letters" dir="ltr" key={step} initial={reduced ? false : {opacity: 0, y: 4}} animate={{opacity:1,y:0}} exit={reduced ? undefined : {opacity:0}} aria-label={t('Step {step}: {word}', { step, word: visible || t('empty') })}>
              {(visible || '∅').split('').map((letter,index) => <span key={index} className={frame && index >= frame.position && index < frame.position+Math.max(1,frame.inserted.length) ? 'changed' : ''}>{letter}</span>)}
            </motion.div></AnimatePresence>
            <p className="muted note" aria-live="polite">{frame ? t('{operation} at position {index} · {before} → {after}', { operation: t(frame.operation[0].toUpperCase()+frame.operation.slice(1)), index: frame.position+1, before: frame.before || '∅', after: frame.after || '∅' }) : t('Start with the source word.')}</p>
            <div className="edit-controls"><button className="icon-button" aria-label={t("Previous edit")} disabled={!step} onClick={() => {setPlaying(false);setStep(value=>value-1)}}><ArrowLeft className="direction-icon" size={17}/></button>
              <button className="secondary compact" onClick={() => {setStep(0);setPlaying(true)}} disabled={!steps.length || playing}><Play size={15}/> {t("Replay")}</button>
              <button className="icon-button" aria-label={t("Next edit")} disabled={step >= steps.length} onClick={() => {setPlaying(false);setStep(value=>value+1)}}><ArrowRight className="direction-icon" size={17}/></button><bdi>{step} / {steps.length}</bdi></div>
          </>}</div>}
      </div>
    </section>
    <section className="panel"><PanelHeading title="Prefix distance matrix" detail="Unrestricted DL costs for pairs of prefixes, including the empty prefix."/>
      {explanation ? <><div className="matrix-wrap" role="region" tabIndex={0} aria-label={t("Prefix distance matrix")}><table className="matrix" dir="ltr"><thead><tr><th scope="col">{t("Source ↓")}</th>{['∅',...explanation.target.split('')].map((letter,i) => <th scope="col" key={i}>{letter}</th>)}</tr></thead>
        <tbody>{explanation.matrix.map((row,i) => <tr key={i}><th scope="row">{i ? explanation.source[i-1] : '∅'}</th>{row.map((value,j) => <td key={j} className={i === explanation.source.length && j === explanation.target.length ? 'matrix-answer' : ''}>{value}</td>)}</tr>)}</tbody></table></div>
        <p className="panel-padding muted note">{t("Transposition can reference earlier matching positions. This is a prefix-cost matrix, and the highlighted terminal cell is the full-string distance.")}</p></> : <Empty title="Compute a word pair" detail="The matrix shows the distance between each source prefix and each target prefix."/>}
    </section>
  </div>
}

function RankingPanel() {
  const { t } = useLanguage()
  const action = useAction<Correction>()
  const row = action.value?.candidates.find(candidate => candidate.word === (action.value?.top3.M2 ?? action.value?.top3.M1)?.[0])
  return <div className="work-grid">
    <section className="panel editor-panel"><PanelHeading title="Observe a correction" detail="Run a query through the actual retrieval and ranking stages."/>
      <CorrectionForm actionLabel="Trace ranking" busy={action.busy} onCancel={() => action.cancel()} onChange={() => action.cancel(true)} onSubmit={value => {void action.run(signal => submit('/compare',value,signal))}}/>
      {action.error && <div className="panel-padding"><Problem>{action.error}</Problem></div>}
    </section>
    <section className="panel reference-panel"><PanelHeading title="From edits to ranks"/>
      <div className="panel-padding"><ol className="flow-list">
        <li><span>1</span><div><strong>{t("Deletion signatures")}</strong><p>{t("Intersect signatures of the normalized spelling with the frozen vocabulary index.")}</p></div></li>
        <li><span>2</span><div><strong>{t("Exact DL verification")}</strong><p>{action.value ? t('{one} distance-one and {two} distance-two candidates.', { one: action.value.candidates.filter(c=>c.edit_distance === 1).length, two: action.value.candidates.filter(c=>c.edit_distance === 2).length }) : t('Keep candidates within one or two edits.')}</p></div></li>
        <li><span>3</span><div><strong>{t("Model-specific ranking")}</strong><p>{row ? t('Inspecting {word}. Its unigram probability is {prior}, and error likelihood is {error}.', { word: row.word, prior: probability(row.unigram_probability), error: probability(row.error_likelihood) }) : t('The prior, error channel, and neighboring bigrams supply log-score terms.')}</p></div></li>
      </ol><Formulae candidate={row}/>{action.value && Object.entries(action.value.top3).map(([model, words])=><p className="candidate-caption" key={model}><strong>{t(modelNames[model as ModelId])}</strong> · <bdi>{words.join(', ') || t('No finite suggestions')}</bdi>{row?.scores[model as ModelId] ? ` · ${t('score {score}', { score: decimal(row.scores[model as ModelId]?.log_score) })}` : ''}</p>)}<ScoreNote/></div>
    </section>
  </div>
}

export function Algorithm() {
  const { t } = useLanguage()
  const [tab,setTab] = useState<'edit' | 'rank'>('edit')
  return <><PageHeading title="Algorithm visualizer" description="Follow the edits, then trace how the frozen models rank the resulting candidates." />
    <div className="page-tabs" role="group" aria-label={t("Algorithm topic")}><button className={tab==='edit'?'selected':''} aria-pressed={tab==='edit'} onClick={()=>setTab('edit')}><GitBranch size={17}/> {t("Edit operations")}</button>
      <button className={tab==='rank'?'selected':''} aria-pressed={tab==='rank'} onClick={()=>setTab('rank')}><FlaskConical size={17}/> {t("Retrieval and ranking")}</button></div>
    {tab==='edit' ? <EditPanel/> : <RankingPanel/>}</>
}
