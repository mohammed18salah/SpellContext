import { useMemo, useState } from 'react'
import { ArrowDownUp, ArrowUpRight, BookOpen, Check, ChevronLeft, ChevronRight, CircleHelp, FlaskConical, ListFilter, ScanText, Search, SlidersHorizontal, Sparkles, Target } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { decimal, integer, probability, replaceToken, submit } from './api'
import type { Candidate, Correction, Metrics, ModelId, Models } from './api'
import { CorrectionForm, Empty, Formulae, Loading, ModelLabel, Output, PageHeading, PanelHeading, Problem, ScoreNote } from './components'
import type { InputPayload } from './components'
import { useAction, useResource } from './hooks'

export function Workspace({ models }: { models: Models | null }) {
  const action = useAction<Correction>()
  const research = useResource<Metrics>('/research/metrics')
  const [applied, setApplied] = useState<{ original: string; preview: string } | null>(null)
  const reduced = useReducedMotion()

  function clear() { action.cancel(true); setApplied(null) }
  function run(query: InputPayload) {
    setApplied(null)
    void action.run(signal => query.mode === 'word'
      ? submit('/correct/word', { word: query.word }, signal)
      : submit('/correct/context', { text: query.text, position: query.position }, signal))
  }
  function apply(word: string) {
    const current = action.value
    if (!current) return
    setApplied({ original: current.original_input, preview: current.selected_token
      ? replaceToken(current.original_input, current.selected_token, word) : word })
  }
  const validated = research.value?.final_test[1]
  return <>
    <PageHeading title="Correction workspace" description="Select an English word and inspect how frequency, spelling edits, and nearby words rank its corrections." />
    <div className="work-grid">
      <section className="panel">
        <PanelHeading icon={<ScanText size={20} />} title="Input" detail="Choose a correction mode, then submit one word." />
        <CorrectionForm onSubmit={run} onChange={clear} busy={action.busy} onCancel={() => action.cancel()} />
        {applied && <motion.div initial={reduced ? false : { opacity: 0, y: 5 }} animate={{ opacity: 1, y: 0 }} className="preview" role="status">
          <strong><Check size={16} /> Applied suggestion</strong>
          <div><span>Original</span><p>{applied.original}</p></div>
          <div><span>Corrected</span><p>{applied.preview}</p></div>
          <button type="button" className="text-button" onClick={() => setApplied(null)}>Discard preview</button>
        </motion.div>}
      </section>
      <section className="panel output-panel" aria-label="Model results">
        <PanelHeading icon={<Sparkles size={19} />} title="Model output" detail="Top-3 suggestions from the frozen models." />
        {action.busy ? <div className="panel-state"><Loading label="Scoring the retrieved candidates" /></div> :
          action.error ? <div className="panel-padding"><Problem>{action.error}</Problem></div> :
          action.value ? <Output result={action.value} onApply={apply} /> :
          <div className="panel-state"><div className="output-empty"><span className="empty-icon"><Target size={29} /></span><h3>{action.notice ?? 'Ready for a correction'}</h3>
            <p>Select a token and run the models to compare their ranked suggestions.</p></div></div>}
        <div className="output-footer"><CircleHelp size={15} /> Suggestions are ranked by log score.</div>
      </section>
    </div>
    <section className="workspace-data" aria-label="Frozen model and research evidence">
      <div className="workspace-fact"><ListFilter size={20} /><div><span>Training vocabulary</span><strong>{models ? integer(models.vocabulary_size) : '—'}</strong><small>Frozen Norvig word types</small></div></div>
      <div className="workspace-fact"><SlidersHorizontal size={20} /><div><span>Candidate radius</span><strong>{models ? models.max_distance : '—'} <small>edits</small></strong><small>Unrestricted Damerau–Levenshtein</small></div></div>
      <div className="workspace-fact"><FlaskConical size={20} /><div><span>Contextual test Top-1</span><strong>{validated ? `${decimal(validated.models[1].top1)}%` : '—'}</strong><small>{validated ? `M2 · ${integer(validated.pairs)} held-out examples` : 'Frozen test evidence'}</small></div></div>
      <a className="workspace-evidence" href="#analytics"><BookOpen size={21} /><span>Research evidence<small>Validation and held-out results</small></span><ArrowUpRight size={16} /></a>
    </section>
  </>
}

type SortKey = 'word' | 'distance' | 'prior' | 'error' | 'M0' | 'M1' | 'M2' | 'score'

function CandidateTable({ result, onSelect, forLab = false }: { result: Correction; onSelect?: (value: string) => void; forLab?: boolean }) {
  const [search, setSearch] = useState('')
  const [distance, setDistance] = useState('all')
  const defaultSort = result.mode === 'context' ? 'M2' : 'M1'
  const [sort, setSort] = useState<{ key: SortKey; ascending: boolean }>({ key: defaultSort, ascending: true })
  const [page, setPage] = useState(0)
  const pageSize = forLab ? 8 : 12
  const m2 = 'M2' in result.top3
  const filtered = useMemo(() => {
    const numeric = (row: Candidate, key: SortKey) => {
      if (key === 'distance') return row.edit_distance
      if (key === 'prior') return row.unigram_probability
      if (key === 'error') return row.error_likelihood
      if (key === 'score') return row.scores[defaultSort]?.log_score
      if (key === 'M0' || key === 'M1' || key === 'M2') return row.scores[key]?.rank
      return null
    }
    const words = result.candidates.filter(row => row.word.includes(search.trim().toLowerCase()) && (distance === 'all' || Number(distance) === row.edit_distance))
    return words.sort((a,b) => {
      const direction = sort.ascending ? 1 : -1
      if (sort.key === 'word') return direction*a.word.localeCompare(b.word)
      const av = numeric(a, sort.key), bv = numeric(b, sort.key)
      if (av == null || bv == null) return av == null ? (bv == null ? a.word.localeCompare(b.word) : 1) : -1
      return direction*(av-bv) || a.word.localeCompare(b.word)
    })
  }, [result, distance, search, sort, defaultSort])
  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize))
  const shown = filtered.slice(page*pageSize, (page+1)*pageSize)
  const headers: { name: string; key: SortKey }[] = [{name:'Candidate',key:'word'}, {name:'Edits',key:'distance'}, {name:'Unigram P(w)',key:'prior'},
    {name:'Error P(x | w)',key:'error'}, {name:'M0 rank',key:'M0'},{name:'M1 rank',key:'M1'},
    ...(m2 ? [{name:'M2 rank',key:'M2' as const}] : []), {name:`${defaultSort} log score`,key:'score'}]
  return <div>
    <div className="table-controls"><label className="search-field"><Search size={16} /><input aria-label="Find a candidate" placeholder="Find a candidate" value={search} onChange={e => {setSearch(e.target.value);setPage(0)}} /></label>
      <label className="filter-field"><span>Edit distance</span><select value={distance} onChange={e => {setDistance(e.target.value);setPage(0)}}><option value="all">All distances</option><option value="1">Distance 1</option><option value="2">Distance 2</option></select></label>
      <p>{integer(result.candidate_count)} retrieved · {integer(filtered.length)} match</p></div>
    <div className="table-scroll"><table><thead><tr>{headers.map(header => <th key={header.key} scope="col" aria-sort={sort.key === header.key ? sort.ascending ? 'ascending' : 'descending' : 'none'}><button onClick={() => {setSort({key:header.key,ascending:sort.key === header.key ? !sort.ascending : !['prior','error','score'].includes(header.key)});setPage(0)}}>{header.name}<ArrowDownUp size={12} /></button></th>)}{forLab && m2 && <th scope="col">M1 → M2</th>}</tr></thead>
      <tbody>{shown.map(row => {
        const change = row.scores.M2 && row.scores.M1 ? row.scores.M1.rank-row.scores.M2.rank : null
        return <tr key={row.word}><th scope="row">{onSelect ? <button className="text-button" onClick={() => onSelect(row.word)}>{row.word}</button> : row.word}</th><td><span className="distance-dot">{row.edit_distance}</span></td><td>{probability(row.unigram_probability)}</td><td>{probability(row.error_likelihood)}</td>
          <td>{row.scores.M0?.rank ?? '—'}</td><td>{row.scores.M1?.rank ?? '—'}</td>{m2 && <td>{row.scores.M2?.rank ?? '—'}</td>}<td>{decimal(row.scores[defaultSort]?.log_score)}</td>{forLab && m2 && <td className={change && change > 0 ? 'positive' : change && change < 0 ? 'negative' : ''}>{change == null ? '—' : change > 0 ? `+${change}` : change}</td>}</tr>
      })}</tbody></table></div>
    {!shown.length && <Empty title={result.candidate_count ? 'No candidates match these filters' : 'No candidates found'} detail={result.candidate_count ? 'Change the search term or distance filter.' : 'No vocabulary entries were retrieved within two edits.'} />}
    <div className="pagination"><span>{shown.length ? `${page*pageSize+1}–${page*pageSize+shown.length} of ${integer(filtered.length)}` : '0 shown'} · display page only</span>
      <button className="icon-button" aria-label="Previous page" disabled={page === 0} onClick={() => setPage(p => p-1)}><ChevronLeft size={17} /></button><span>Page {page+1} of {totalPages}</span><button className="icon-button" aria-label="Next page" disabled={page+1 >= totalPages} onClick={() => setPage(p => p+1)}><ChevronRight size={17} /></button></div>
  </div>
}

export function ComparisonPage({ lab }: { lab: boolean }) {
  const action = useAction<Correction>()
  const [chosen, setChosen] = useState<string | null>(null)
  const candidate = action.value?.candidates.find(row => row.word === chosen)
    ?? action.value?.candidates.find(row => row.word === (action.value?.top3.M2 ?? action.value?.top3.M1)?.[0])
  return <>
    <PageHeading title={lab ? 'Model lab' : 'Candidate explorer'} description={lab ? 'Compare real M0, M1, and M2 rankings and inspect what each term contributes.' : 'Search and sort the complete frozen-vocabulary candidate pool for a selected spelling.'} />
    <div className="work-grid">
      <section className="panel"><PanelHeading icon={lab ? <FlaskConical size={20} /> : <Search size={20} />} title={lab ? 'Model experiment' : 'Candidate query'} detail="Select a token or enter a single spelling." />
        <CorrectionForm actionLabel={lab ? 'Compare models' : 'Retrieve candidates'} exampleLabel="Acress probes" onSubmit={data => {setChosen(null); void action.run(signal => submit(lab ? '/compare' : '/candidates', data, signal))}} onChange={() => {setChosen(null);action.cancel(true)}} onCancel={() => action.cancel()} busy={action.busy} />
      </section>
      <section className="panel"><PanelHeading icon={<ListFilter size={20} />} title={lab ? 'Score decomposition' : 'Retrieval policy'} detail={lab ? 'Select a candidate in the rankings to inspect its terms.' : 'The same exact-distance set for all applicable models.'} />
        <div className="panel-padding">
          {lab ? <><Formulae candidate={candidate} />{candidate && <><p className="candidate-caption">Inspecting <strong>{candidate.word}</strong> · edit distance {candidate.edit_distance}</p>
            <dl className="score-parts"><div><dt>Log prior</dt><dd>{decimal(candidate.log_prior, 4)}</dd></div><div><dt>Log channel</dt><dd>{decimal(candidate.scores.M1?.log_error_likelihood, 4)}</dd></div>
            {candidate.scores.M2 && <><div><dt>Left bigram log</dt><dd>{decimal(candidate.scores.M2.left_log_probability,4)}</dd></div><div><dt>Right bigram log</dt><dd>{decimal(candidate.scores.M2.right_log_probability,4)}</dd></div><div><dt>Weighted context</dt><dd>{decimal(candidate.scores.M2.weighted_context,4)}</dd></div></>}</dl></>}
            <ScoreNote /><p className="muted note">M2 uses the immediate neighbors. The same contextual term can lift one candidate and lower another in the ranking.</p></> :
            <><ol className="flow-list"><li><span>1</span><div><strong>Normalize</strong><p>Validate the observed English token.</p></div></li><li><span>2</span><div><strong>Retrieve signatures</strong><p>Find frozen vocabulary words with shared deletion signatures.</p></div></li><li><span>3</span><div><strong>Verify exact distance</strong><p>Keep the full set at distance one or two, then score the shared pool.</p></div></li></ol><ScoreNote /></>}
        </div>
      </section>
    </div>
    {action.error && <Problem>{action.error}</Problem>}
    {action.notice && <p className="muted" role="status">{action.notice}</p>}
    {action.value && <section className="panel lower-panel"><PanelHeading title={`Rankings for “${action.value.observed}”`} detail={`${decimal(action.value.duration_ms,1)} ms · ${action.value.lexical_cache_hit ? 'lexical cache hit' : 'lexical scores computed'}`} />
      {lab && action.value.candidate_count > 0 && <div className="comparison-winners">{Object.entries(action.value.top3).map(([model, words]) => <div key={model}><ModelLabel id={model as ModelId} /> <span>{words.join('  ·  ') || 'No finite scores'}</span></div>)}</div>}
      <CandidateTable result={action.value} onSelect={lab ? setChosen : undefined} forLab={lab} /></section>}
  </>
}
