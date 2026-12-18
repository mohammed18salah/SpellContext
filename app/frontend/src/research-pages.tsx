import { useState } from 'react'
import { ArrowDownRight, ArrowUpRight, ChevronRight, ExternalLink, Search } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { decimal, integer } from './api'
import type { Cohort, EvidenceCase, Experiments, Figure, Metrics, ModelId } from './api'
import { Disclosure, Empty, Formulae, Loading, ModelLabel, PageHeading, PanelHeading, Problem, ScoreNote } from './components'
import { useResource } from './hooks'

function CohortPanel({ cohort }: { cohort: Cohort }) {
  return <section className="panel cohort-panel" aria-label={cohort.label}>
    <PanelHeading title={cohort.label} detail={`${integer(cohort.pairs)} examples · ${cohort.dataset}`} />
    <div className="comparison-plot"><ResponsiveContainer width="100%" height={206} minWidth={0}>
      <BarChart accessibilityLayer title={`${cohort.label} model accuracy`} data={cohort.models} margin={{top: 9, right: 12, left: 0, bottom: 3}} barSize={27}>
        <CartesianGrid vertical={false} stroke="var(--line)" />
        <XAxis dataKey="id" tick={{fill:'var(--muted)', fontSize:12}} axisLine={false} tickLine={false}/>
        <YAxis width={43} domain={[0,100]} tickFormatter={n => `${n}%`} tick={{fill:'var(--muted)',fontSize:11}} axisLine={false} tickLine={false}/>
        <Tooltip formatter={value => `${decimal(Number(value))}%`} cursor={{fill:'var(--surface)'}}
          contentStyle={{background:'var(--paper)',border:'1px solid var(--line-strong)',color:'var(--ink)',borderRadius:4}}/>
        <Legend />
        <Bar dataKey="top1" name="Top-1" fill="var(--chart-top1)" radius={[2,2,0,0]} isAnimationActive={false}/>
        <Bar dataKey="top3" name="Top-3" fill="var(--chart-top3)" radius={[2,2,0,0]} isAnimationActive={false}/>
      </BarChart>
    </ResponsiveContainer></div>
    <div className="table-scroll"><table><thead><tr><th scope="col">Model</th><th scope="col">Top-1</th><th scope="col">Top-3</th></tr></thead><tbody>{cohort.models.map(model=><tr key={model.id}><th scope="row"><ModelLabel id={model.id}/></th><td><strong>{decimal(model.top1)}%</strong> <span className="muted">({integer(model.top1_count)})</span></td><td><strong>{decimal(model.top3)}%</strong> <span className="muted">({integer(model.top3_count)})</span></td></tr>)}</tbody></table></div>
    <dl className="metric-foot"><div><dt>Coverage</dt><dd>{decimal(cohort.coverage)}% <small>({integer(cohort.covered)})</small></dd></div><div><dt>Top-1 gain</dt><dd className="positive">+{decimal(cohort.top1_gain)} pp</dd></div><div><dt>Fixes / regressions</dt><dd>{integer(cohort.fixes)} / {integer(cohort.regressions)}</dd></div>
      {cohort.beyond_two !== null && <div><dt>Beyond two edits</dt><dd>{integer(cohort.beyond_two)} <small>({decimal(100*cohort.beyond_two/cohort.pairs)}%)</small></dd></div>}
      {cohort.out_of_vocabulary !== null && <div><dt>Outside vocabulary</dt><dd>{integer(cohort.out_of_vocabulary)}</dd></div>}
      {cohort.exact_mcnemar_p && <div><dt>Nominal McNemar p</dt><dd className="small mono">{cohort.exact_mcnemar_p}</dd></div>}</dl>
    <footer className="panel-source">{cohort.source}</footer>
  </section>
}

function Grid({ experiments }: { experiments: Experiments }) {
  const [metric,setMetric] = useState<'top1'|'top3'>('top1')
  const alphas = [...new Set(experiments.grid.map(row=>row.alpha))].sort((a,b)=>a-b)
  const weights = [...new Set(experiments.grid.map(row=>row.weight))].sort((a,b)=>a-b)
  return <section className="panel"><PanelHeading title="Bigram tuning grid" detail="Phase 7 contextual validation · 15 configurations on one cohort."/>
    <div className="panel-padding"><div className="heat-controls"><label>Accuracy metric<select value={metric} onChange={e=>setMetric(e.target.value as 'top1'|'top3')}><option value="top1">Top-1</option><option value="top3">Top-3</option></select></label><span>Selected α {experiments.selected_alpha} · λ {experiments.selected_weight}</span></div>
      <div className="table-scroll" role="region" tabIndex={0} aria-label="Bigram tuning grid values"><table className="heat-table"><thead><tr><th scope="col">α / λ</th>{weights.map(weight=><th scope="col" key={weight}>{weight}</th>)}</tr></thead>
        <tbody>{alphas.map(alpha=><tr key={alpha}><th scope="row">{alpha}</th>{weights.map(weight=>{const value=experiments.grid.find(row=>row.alpha===alpha&&row.weight===weight)?.[metric]; const selected=alpha===experiments.selected_alpha&&weight===experiments.selected_weight;return <td key={weight}><span className={selected?'picked':''} style={{backgroundColor:`rgb(var(--heat-rgb) / ${value ? value/240 : .1})`}}>{value==null?'—':`${decimal(value)}%`}{selected&&<span className="sr-only"> selected</span>}</span></td>})}</tr>)}</tbody></table></div>
    </div></section>
}

function Figures({ figures }: { figures: Figure[] }) {
  const [group,setGroup] = useState('phase8_test')
  const current = figures.filter(figure=>figure.group===group)
  const [chosen,setChosen] = useState<string | null>(null)
  const selected = current.find(item=>item.id===chosen) ?? current[0]
  return <section className="panel lower-panel"><PanelHeading title="Archived figures" detail="Original figures from the audited Kaggle runs." />
    <div className="panel-padding"><div className="figure-controls"><label>Cohort<select value={group} onChange={e=>{setGroup(e.target.value);setChosen(null)}}><option value="phase8_test">Phase 8 final test</option><option value="phase7_validation">Phase 7 validation</option><option value="phase5_validation">Phase 5 validation</option></select></label>
      <label>Figure<select value={selected?.id ?? ''} onChange={e=>setChosen(e.target.value)}>{current.map(item=><option key={item.id} value={item.id}>{item.title}</option>)}</select></label></div>
      {selected && <figure className="archived-figure"><img src={selected.png} alt={selected.title} loading="lazy"/><figcaption>{selected.source}<a href={selected.svg} target="_blank" rel="noreferrer">Open SVG <ExternalLink size={13}/></a></figcaption></figure>}</div></section>
}

export function Analytics() {
  const metrics = useResource<Metrics>('/research/metrics')
  const experiments = useResource<Experiments>('/research/experiments')
  const figures = useResource<Figure[]>('/research/figures')
  const [split,setSplit] = useState<'test'|'validation'>('test')
  const cohorts = metrics.value ? split==='test'?metrics.value.final_test:metrics.value.validation : []
  return <><PageHeading title="Analytics" description="Compare validation and held-out experiments using the audited figures and prediction totals."/>
    <div className="page-tabs" role="group" aria-label="Experiment split"><button className={split==='test'?'selected':''} aria-pressed={split==='test'} onClick={()=>setSplit('test')}>Final test</button><button className={split==='validation'?'selected':''} aria-pressed={split==='validation'} onClick={()=>setSplit('validation')}>Validation</button></div>
    {metrics.error ? <Problem retry={metrics.retry}>{metrics.error}</Problem> : !metrics.value ? <Loading label="Loading audited metrics" /> : <>
      <div className="cohort-grid">{cohorts.slice(0,2).map(cohort=><CohortPanel key={cohort.id} cohort={cohort}/>)}</div>
      {cohorts[2] && <Disclosure title="Isolated sensitivity analysis · forms absent from development"><CohortPanel cohort={cohorts[2]}/></Disclosure>}
      <section className="panel lower-panel"><PanelHeading title="Dataset partitions" detail={`${integer(metrics.value.raw_pairs)} parsed Birkbeck pairs · ${integer(metrics.value.eligible_pairs)} eligible · ${integer(metrics.value.vocabulary_size)} frozen vocabulary types`}/>
        <div className="table-scroll" role="region" tabIndex={0} aria-label="Dataset partition counts"><table><thead><tr><th scope="col">Split</th><th scope="col">Birkbeck pairs</th><th scope="col">Norvig sentences</th><th scope="col">Norvig tokens</th></tr></thead><tbody>{metrics.value.splits.map(row=><tr key={row.name}><th scope="row">{row.name}</th><td>{integer(row.pairs)}</td><td>{integer(row.sentences)}</td><td>{integer(row.tokens)}</td></tr>)}</tbody></table></div>
      </section>
    </>}
    {experiments.error && <Problem retry={experiments.retry}>{experiments.error}</Problem>}
    {experiments.value && <div className="work-grid lower-panel"><Grid experiments={experiments.value}/><section className="panel"><PanelHeading title="Execution measurements" detail="Archived Kaggle measurements." />
      <dl className="execution">{experiments.value.measurements.map(row=><div key={row.stage}><dt>{row.stage}<small>{row.cohort}</small></dt><dd>{decimal(row.value)} {row.unit}</dd></div>)}</dl>
      <p className="panel-padding muted note">The synthetic contextual test matched {integer(experiments.value.contextual_matched)} of {integer(experiments.value.contextual_available)} isolated test pairs. Coverage and accuracy use their own cohort denominators.</p></section></div>}
    {figures.error ? <Problem retry={figures.retry}>{figures.error}</Problem> : figures.value && <Figures figures={figures.value}/>}</>
}

function CaseDetail({ item }: { item: EvidenceCase }) {
  const [filter,setFilter] = useState('')
  const candidates = item.candidates.filter(([word])=>word.includes(filter.trim().toLowerCase()))
  const table = Array.isArray(item.score_components) ? item.score_components : item.score_components.M1 ?? []
  return <section className="panel case-detail"><PanelHeading title={`${item.observed} → ${item.target}`} detail={`${item.pair_id} · ${item.cohort} final test`} />
    <div className="panel-padding"><div className="case-tags"><span>{item.category}</span><span>Exact distance {item.distance}</span><span>{item.covered?'Gold retrieved':'Gold absent'}</span>{item.oov&&<span>Gold outside vocabulary</span>}</div>
      {item.corrupted && <div className="case-text"><strong>Corrupted sentence</strong><p>{item.corrupted}</p><strong>Original sentence</strong><p>{item.sentence}</p></div>}
      <div className="case-text"><strong>Observed result</strong><p>{item.measured}</p></div>
      <div className="comparison-winners">{Object.entries(item.rankings).map(([model, words])=><div key={model}><ModelLabel id={model as ModelId}/><span>{words.join(' · ') || 'No finite suggestions'}</span></div>)}</div>
      <div className="table-scroll" role="region" tabIndex={0} aria-label="Archived candidate scores"><table><thead><tr><th scope="col">Candidate</th><th scope="col">Log prior</th><th scope="col">Log channel</th><th scope="col">M1 score</th>{item.cohort==='contextual'&&<th scope="col">M2 score</th>}</tr></thead><tbody>{table.map((row,i)=><tr key={i}><th scope="row">{String(row.word)}</th>{['log_prior','log_error_likelihood','log_score',...(item.cohort==='contextual'?['m2_log_score']:[])].map(key=><td key={key}>{typeof row[key]==='number'?decimal(row[key]):'—'}</td>)}</tr>)}</tbody></table></div>
      <div className="case-text hypothesis"><strong>Linguistic hypothesis</strong><p>{item.hypothesis ?? 'No hypothesis was recorded for this case.'}</p></div>
      <Disclosure title={`Complete archived candidate list · ${integer(item.candidates.length)}`}><label className="search-field"><Search size={15}/><input aria-label="Search archived candidates" value={filter} onChange={e=>setFilter(e.target.value)} placeholder="Search this candidate list"/></label><div className="case-candidates">{candidates.map(([word,distance])=><span key={word}>{word} <small>{distance}</small></span>)}{!candidates.length && <p>No candidates match.</p>}</div></Disclosure>
    </div></section>
}

export function ErrorAnalysis() {
  const evidence = useResource<EvidenceCase[]>('/research/errors')
  const [id,setId] = useState<string | null>(null)
  const chosen = evidence.value?.find(item=>item.id===id) ?? evidence.value?.[0]
  return <><PageHeading title="Error analysis" description="Inspect genuine held-out outcomes, the complete candidate pools, and separately labeled hypotheses."/>
    {evidence.error ? <Problem retry={evidence.retry}>{evidence.error}</Problem> : !chosen ? <Loading label="Loading archived cases"/> :
      <div className="error-grid"><section className="panel case-index"><PanelHeading title="Verified cases" detail="Phase 8 held-out predictions"/>
        <div className="case-list" role="region" aria-label="Verified cases" tabIndex={0}>
          {evidence.value?.map(item=><button key={item.id} aria-pressed={chosen.id===item.id} onClick={()=>setId(item.id)}><span>{item.category}<strong>{item.observed} <ChevronRight size={13}/> {item.target}</strong></span>{item.category.includes('correction') || item.category==='Ambiguous spelling' ? <ArrowUpRight size={17} className="positive"/> : <ArrowDownRight size={17} className="negative"/>}</button>)}
        </div></section>
        <CaseDetail key={chosen.id} item={chosen}/></div>}</>
}

export function Research() {
  const metrics = useResource<Metrics>('/research/metrics')
  const experiments = useResource<Experiments>('/research/experiments')
  return <><PageHeading title="Research" description="The dataset, model assumptions, and held-out evidence behind SpellContext."/>
    <div className="work-grid research-grid"><section className="panel"><PanelHeading title="Research question"/><div className="panel-padding prose">
      <p>How much do an edit-error channel and immediate context improve correction of a known misspelled English token? This implementation follows academic NLP Project 7.</p>
      <h3>Corpora and preprocessing</h3><p>Norvig's <code>big.txt</code> supplies unigram and bigram training text. Birkbeck supplies word-level observed and intended spellings. The pipeline normalizes single ASCII words, audits exclusions and deduplicates normalized sentences and eligible pairs.</p>
      <h3>Partitioning decision</h3><p>Birkbeck was split by normalized intended word. The channel was estimated on the training partition, parameter choices were made on validation, and final scoring used the target-disjoint test partition. This in-corpus design is an adaptation of the assignment's use of Birkbeck for test misspellings.</p>
      <h3>Limits of the contextual benchmark</h3><p>Observed Birkbeck spellings were injected into held-out Norvig sentences at known positions. The join favors targets with matching contexts. The result measures reranking at an indicated token. Natural noisy text and automatic error detection are outside its benchmark scope.</p>
    </div></section>
    <section className="panel"><PanelHeading title="Model architecture"/><div className="panel-padding prose"><Formulae/><ScoreNote/><p>Candidate retrieval intersects deletion signatures with a frozen lexical index, then applies exact unrestricted Damerau–Levenshtein verification. All models share the same retrieved set.</p>
      <h3>Kaggle experiments</h3><p>Phase 5 compared the unigram and channel on isolated validation. Phase 7 selected context parameters on the synthetic contextual validation join. Phase 8 evaluated the frozen models on the final held-out data.</p>
      {experiments.value && <p>Selected bigram smoothing α = {experiments.value.selected_alpha} and context weight λ = {experiments.value.selected_weight}. The final contextual join contains {integer(experiments.value.contextual_matched)} of {integer(experiments.value.contextual_available)} source pairs.</p>}
      <h3>Limits on accuracy</h3><p>The radius and training vocabulary cap candidate coverage. Hard edit alignment and uniform positions simplify the channel, and two neighbors provide limited context. Repeated gold words and observed spellings qualify the nominal McNemar values.</p></div></section></div>
    {metrics.error ? <Problem retry={metrics.retry}>{metrics.error}</Problem> : metrics.value ? <section className="panel lower-panel"><PanelHeading title="Verified final evaluation" detail={metrics.value.dataset_id}/><div className="research-links"><a href="#analytics">Final metrics and archived figures <ChevronRight size={17}/></a><a href="#errors">Traceable test cases and score components <ChevronRight size={17}/></a><a href="/api/research/metrics" target="_blank" rel="noreferrer">Machine-readable cohort evidence <ExternalLink size={16}/></a></div></section> : <Empty title="Loading frozen experiments" detail="The local API supplies the audited cohort totals."/>}
    <section className="panel lower-panel"><PanelHeading title="References"/><div className="research-links"><a href="https://norvig.com/spell-correct.html" target="_blank" rel="noreferrer">Peter Norvig · spelling correction and big.txt <ExternalLink size={16}/></a><a href="https://titan.dcs.bbk.ac.uk/~roger/corpora.html" target="_blank" rel="noreferrer">Roger Mitton · Birkbeck spelling error corpus <ExternalLink size={16}/></a><a href="https://aclanthology.org/C90-2036/" target="_blank" rel="noreferrer">Kernighan, Church, and Gale · Noisy Channel spelling correction <ExternalLink size={16}/></a><a href="https://doi.org/10.1145/321879.321880" target="_blank" rel="noreferrer">Lowrance and Wagner · unrestricted edit distance <ExternalLink size={16}/></a></div></section>
  </>
}
