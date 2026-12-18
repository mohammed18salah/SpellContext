import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, BookOpen, FlaskConical, GitBranch, Play, Search, Waypoints } from 'lucide-react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { decimal, modelNames, probability, submit } from './api'
import type { Correction, Explanation, ModelId } from './api'
import { CorrectionForm, Empty, Formulae, Loading, PageHeading, PanelHeading, Problem, ScoreNote } from './components'
import { useAction } from './hooks'

const examples = [
  { label: 'Insertion', source: 'speling', target: 'spelling' },
  { label: 'Deletion', source: 'lettter', target: 'letter' },
  { label: 'Substitution', source: 'bet', target: 'bat' },
  { label: 'Adjacent transposition', source: 'teh', target: 'the' },
  { label: 'Unrestricted DL', source: 'ca', target: 'abc' },
]

function EditPanel() {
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
    <section className="panel"><PanelHeading icon={<GitBranch size={20} />} title="Edit path" detail="Inspect a shortest replayable script within two edits." />
      <div className="panel-padding"><div className="example-pills">{examples.map(example => <button key={example.label} className="secondary compact" onClick={() => {setSource(example.source);setTarget(example.target);inspect(example.source,example.target)}}>{example.label}</button>)}</div>
        <form onSubmit={event => {event.preventDefault();inspect(source,target)}}><div className="edit-inputs"><label>Source<input value={source} maxLength={24} spellCheck={false} onChange={e => {setSource(e.target.value);action.cancel(true);setPlaying(false);setStep(0)}}/></label>
          <label>Target<input value={target} maxLength={24} spellCheck={false} onChange={e => {setTarget(e.target.value);action.cancel(true);setPlaying(false);setStep(0)}}/></label></div>
          <button className="primary" disabled={action.busy} type="submit">{action.busy ? <Loading label="Computing path"/> : 'Compute distance'}</button></form>
        {action.error && <Problem>{action.error}</Problem>}
        {explanation && <div className="edit-output"><div className="field-label"><strong>Exact unrestricted distance</strong><span className="score-number">{explanation.distance}</span></div>
          {explanation.steps === null ? <p className="note muted">The matrix gives the exact distance. The archived alignment helper produces scripts through two edits, so no path is animated for this pair.</p> : <>
            <AnimatePresence mode="wait"><motion.div className="edit-letters" key={step} initial={reduced ? false : {opacity: 0, y: 4}} animate={{opacity:1,y:0}} exit={reduced ? undefined : {opacity:0}} aria-label={`Step ${step}: ${visible || 'empty'}`}>
              {(visible || '∅').split('').map((letter,index) => <span key={index} className={frame && index >= frame.position && index < frame.position+Math.max(1,frame.inserted.length) ? 'changed' : ''}>{letter}</span>)}
            </motion.div></AnimatePresence>
            <p className="muted note" aria-live="polite">{frame ? `${frame.operation[0].toUpperCase()+frame.operation.slice(1)} at position ${frame.position+1} · ${frame.before || '∅'} → ${frame.after || '∅'}` : 'Start with the source word.'}</p>
            <div className="edit-controls"><button className="icon-button" aria-label="Previous edit" disabled={!step} onClick={() => {setPlaying(false);setStep(value=>value-1)}}><ArrowLeft size={17}/></button>
              <button className="secondary compact" onClick={() => {setStep(0);setPlaying(true)}} disabled={!steps.length || playing}><Play size={15}/> Replay</button>
              <button className="icon-button" aria-label="Next edit" disabled={step >= steps.length} onClick={() => {setPlaying(false);setStep(value=>value+1)}}><ArrowRight size={17}/></button><span>{step} / {steps.length}</span></div>
          </>}</div>}
      </div>
    </section>
    <section className="panel"><PanelHeading icon={<Waypoints size={20} />} title="Prefix distance matrix" detail="Unrestricted DL costs for pairs of prefixes, including the empty prefix."/>
      {explanation ? <><div className="matrix-wrap"><table className="matrix"><thead><tr><th scope="col">Source ↓</th>{['∅',...explanation.target.split('')].map((letter,i) => <th scope="col" key={i}>{letter}</th>)}</tr></thead>
        <tbody>{explanation.matrix.map((row,i) => <tr key={i}><th scope="row">{i ? explanation.source[i-1] : '∅'}</th>{row.map((value,j) => <td key={j} className={i === explanation.source.length && j === explanation.target.length ? 'matrix-answer' : ''}>{value}</td>)}</tr>)}</tbody></table></div>
        <p className="panel-padding muted note">Transposition can reference earlier matching positions. This is a prefix-cost matrix, and the highlighted terminal cell is the full-string distance.</p></> : <Empty title="Compute a word pair" detail="The matrix shows the distance between each source prefix and each target prefix."/>}
    </section>
  </div>
}

function RankingPanel() {
  const action = useAction<Correction>()
  const row = action.value?.candidates.find(candidate => candidate.word === (action.value?.top3.M2 ?? action.value?.top3.M1)?.[0])
  return <div className="work-grid">
    <section className="panel"><PanelHeading icon={<Search size={20}/>} title="Observe a correction" detail="Run a query through the actual retrieval and ranking stages."/>
      <CorrectionForm actionLabel="Trace ranking" busy={action.busy} onCancel={() => action.cancel()} onChange={() => action.cancel(true)} onSubmit={value => {void action.run(signal => submit('/compare',value,signal))}}/>
      {action.error && <div className="panel-padding"><Problem>{action.error}</Problem></div>}
    </section>
    <section className="panel"><PanelHeading icon={<BookOpen size={20}/>} title="From edits to ranks"/>
      <div className="panel-padding"><ol className="flow-list">
        <li><span>1</span><div><strong>Deletion signatures</strong><p>Intersect signatures of the normalized spelling with the frozen vocabulary index.</p></div></li>
        <li><span>2</span><div><strong>Exact DL verification</strong><p>{action.value ? `${action.value.candidates.filter(c=>c.edit_distance === 1).length} distance-one and ${action.value.candidates.filter(c=>c.edit_distance === 2).length} distance-two candidates.` : 'Keep candidates within one or two edits.'}</p></div></li>
        <li><span>3</span><div><strong>Model-specific ranking</strong><p>{row ? `Inspecting ${row.word}. Its unigram probability is ${probability(row.unigram_probability)}, and error likelihood is ${probability(row.error_likelihood)}.` : 'The prior, error channel, and neighboring bigrams supply log-score terms.'}</p></div></li>
      </ol><Formulae candidate={row}/>{action.value && Object.entries(action.value.top3).map(([model, words])=><p className="candidate-caption" key={model}><strong>{modelNames[model as ModelId]}</strong> · {words.join(', ') || 'No finite suggestions'}{row?.scores[model as ModelId] ? ` · score ${decimal(row.scores[model as ModelId]?.log_score)}` : ''}</p>)}<ScoreNote/></div>
    </section>
  </div>
}

export function Algorithm() {
  const [tab,setTab] = useState<'edit' | 'rank'>('edit')
  return <><PageHeading title="Algorithm visualizer" description="Follow the edits, then trace how the frozen models rank the resulting candidates." />
    <div className="page-tabs" role="group" aria-label="Algorithm topic"><button className={tab==='edit'?'selected':''} aria-pressed={tab==='edit'} onClick={()=>setTab('edit')}><GitBranch size={17}/> Edit operations</button>
      <button className={tab==='rank'?'selected':''} aria-pressed={tab==='rank'} onClick={()=>setTab('rank')}><FlaskConical size={17}/> Retrieval and ranking</button></div>
    {tab==='edit' ? <EditPanel/> : <RankingPanel/>}</>
}
