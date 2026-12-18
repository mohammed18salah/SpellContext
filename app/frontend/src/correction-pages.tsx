import { useMemo, useState } from 'react'
import { ArrowDownUp, ArrowUpRight, Check, ChevronLeft, ChevronRight, CircleHelp, Search } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { decimal, integer, probability, replaceToken, submit } from './api'
import type { Candidate, Correction, Metrics, ModelId, Models } from './api'
import { CorrectionForm, Empty, Formulae, Loading, ModelLabel, Output, PageHeading, PanelHeading, Problem, ScoreNote } from './components'
import type { InputPayload } from './components'
import { useAction, useResource } from './hooks'
import { useLanguage } from './language'

export function Workspace({ models }: { models: Models | null }) {
  const { t } = useLanguage()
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
    <PageHeading title="Correction workspace" description="Analyze a word on its own or select it in a sentence to compare ranked corrections." />
    <div className="work-grid">
      <section className="panel editor-panel">
        <PanelHeading title="Input" />
        <CorrectionForm markSpelling onSubmit={run} onChange={clear} busy={action.busy} onCancel={() => action.cancel()} />
        {applied && <motion.div initial={reduced ? false : { opacity: 0, y: 5 }} animate={{ opacity: 1, y: 0 }} className="preview" role="status">
          <strong><Check size={16} /> {t("Applied suggestion")}</strong>
          <div><span>{t("Original")}</span><p dir="ltr">{applied.original}</p></div>
          <div><span>{t("Corrected")}</span><p dir="ltr">{applied.preview}</p></div>
          <button type="button" className="text-button" onClick={() => setApplied(null)}>{t("Discard preview")}</button>
        </motion.div>}
      </section>
      <section className="panel output-panel" aria-label={t("Model results")}>
        <PanelHeading title="Model output" detail="Top-3 suggestions from the active models." />
        {action.busy ? <div className="panel-state"><Loading label="Scoring the retrieved candidates" /></div> :
          action.error ? <div className="panel-padding"><Problem>{action.error}</Problem></div> :
          action.value ? <Output result={action.value} onApply={apply} /> :
          <div className="panel-state"><div className="output-empty"><h3>{t(action.notice ?? 'Ready for a correction')}</h3>
            <p>{t("Select a token and run the models to compare their ranked suggestions.")}</p></div></div>}
        <div className="output-footer"><CircleHelp size={15} /> {t("Suggestions are ranked by log score.")}</div>
      </section>
    </div>
    <section className="workspace-data" aria-label={t("Frozen model and research evidence")}>
      <div className="workspace-fact"><span>{t("Training vocabulary")}</span><strong>{models ? integer(models.vocabulary_size) : '—'}</strong><small>{t("Word types in the active model")}</small></div>
      <div className="workspace-fact"><span>{t("Candidate radius")}</span><strong>{models ? models.max_distance : '—'} <small>{t("edits")}</small></strong><small>{t("Unrestricted Damerau–Levenshtein")}</small></div>
      <div className="workspace-fact"><span>{t("Contextual test Top-1")}</span><strong>{validated ? `${decimal(validated.models[1].top1)}%` : '—'}</strong><small>{validated ? t('M2 · {count} held-out examples', { count: integer(validated.pairs) }) : t('Frozen test evidence')}</small></div>
      <a className="workspace-evidence" href="#analytics"><span>{t("Research evidence")}<small>{t("Validation and held-out results")}</small></span><ArrowUpRight size={16} aria-hidden="true" /></a>
    </section>
  </>
}

type SortKey = 'word' | 'distance' | 'prior' | 'error' | 'M0' | 'M1' | 'M2' | 'score'

function CandidateTable({ result, onSelect, forLab = false }: { result: Correction; onSelect?: (value: string) => void; forLab?: boolean }) {
  const { t } = useLanguage()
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
    ...(m2 ? [{name:'M2 rank',key:'M2' as const}] : []), {name:t('{model} log score', { model: defaultSort }),key:'score'}]
  return <div>
    <div className="table-controls"><label className="search-field"><Search size={16} /><input dir="auto" aria-label={t("Find a candidate")} placeholder={t("Find a candidate")} value={search} onChange={e => {setSearch(e.target.value);setPage(0)}} /></label>
      <label className="filter-field"><span>{t("Edit distance")}</span><select value={distance} onChange={e => {setDistance(e.target.value);setPage(0)}}><option value="all">{t("All distances")}</option><option value="1">{t("Distance 1")}</option><option value="2">{t("Distance 2")}</option></select></label>
      <p>{t('{total} retrieved · {count} match', { total: integer(result.candidate_count), count: integer(filtered.length) })}</p></div>
    <div className="table-scroll" role="region" tabIndex={0} aria-label={t("Candidate rankings")}><table><thead><tr>{headers.map(header => <th key={header.key} scope="col" aria-sort={sort.key === header.key ? sort.ascending ? 'ascending' : 'descending' : 'none'}><button onClick={() => {setSort({key:header.key,ascending:sort.key === header.key ? !sort.ascending : !['prior','error','score'].includes(header.key)});setPage(0)}}>{t(header.name)}<ArrowDownUp size={12} /></button></th>)}{forLab && m2 && <th scope="col"><bdi>M1 → M2</bdi></th>}</tr></thead>
      <tbody>{shown.map(row => {
        const change = row.scores.M2 && row.scores.M1 ? row.scores.M1.rank-row.scores.M2.rank : null
        return <tr key={row.word}><th scope="row">{onSelect ? <button className="text-button" onClick={() => onSelect(row.word)}>{row.word}</button> : row.word}</th><td><span className="distance-dot">{row.edit_distance}</span></td><td>{probability(row.unigram_probability)}</td><td>{probability(row.error_likelihood)}</td>
          <td>{row.scores.M0?.rank ?? '—'}</td><td>{row.scores.M1?.rank ?? '—'}</td>{m2 && <td>{row.scores.M2?.rank ?? '—'}</td>}<td>{decimal(row.scores[defaultSort]?.log_score)}</td>{forLab && m2 && <td className={change && change > 0 ? 'positive' : change && change < 0 ? 'negative' : ''}>{change == null ? '—' : change > 0 ? `+${change}` : change}</td>}</tr>
      })}</tbody></table></div>
    {!shown.length && <Empty title={result.candidate_count ? 'No candidates match these filters' : 'No candidates found'} detail={result.candidate_count ? 'Change the search term or distance filter.' : 'No vocabulary entries were retrieved within two edits.'} />}
    <div className="pagination"><span>{shown.length ? t('{start}–{end} of {total}', { start: page*pageSize+1, end: page*pageSize+shown.length, total: integer(filtered.length) }) : t('0 shown')} · {t('display page only')}</span>
      <button className="icon-button" aria-label={t("Previous page")} disabled={page === 0} onClick={() => setPage(p => p-1)}><ChevronLeft className="direction-icon" size={17} /></button><span>{t('Page {page} of {total}', { page: page+1, total: totalPages })}</span><button className="icon-button" aria-label={t("Next page")} disabled={page+1 >= totalPages} onClick={() => setPage(p => p+1)}><ChevronRight className="direction-icon" size={17} /></button></div>
  </div>
}

export function ComparisonPage({ lab }: { lab: boolean }) {
  const { t } = useLanguage()
  const action = useAction<Correction>()
  const [chosen, setChosen] = useState<string | null>(null)
  const candidate = action.value?.candidates.find(row => row.word === chosen)
    ?? action.value?.candidates.find(row => row.word === (action.value?.top3.M2 ?? action.value?.top3.M1)?.[0])
  return <>
    <PageHeading title={lab ? 'Model lab' : 'Candidate explorer'} description={lab ? 'Compare real M0, M1, and M2 rankings and inspect what each term contributes.' : 'Search and sort the complete frozen-vocabulary candidate pool for a selected spelling.'} />
    <div className="work-grid">
      <section className="panel editor-panel"><PanelHeading title={lab ? 'Model experiment' : 'Candidate query'} />
        <CorrectionForm actionLabel={lab ? 'Compare models' : 'Retrieve candidates'} exampleLabel="Acress probes" onSubmit={data => {setChosen(null); void action.run(signal => submit(lab ? '/compare' : '/candidates', data, signal))}} onChange={() => {setChosen(null);action.cancel(true)}} onCancel={() => action.cancel()} busy={action.busy} />
      </section>
      <section className="panel reference-panel"><PanelHeading title={lab ? 'Score decomposition' : 'Retrieval policy'} detail={lab ? 'Select a candidate in the rankings to inspect its terms.' : 'The same exact-distance set for all applicable models.'} />
        <div className="panel-padding">
          {lab ? <><Formulae candidate={candidate} />{candidate && <><p className="candidate-caption">{t('Inspecting')} <strong dir="ltr">{candidate.word}</strong> · {t('edit distance {distance}', { distance: candidate.edit_distance })}</p>
            <dl className="score-parts"><div><dt>{t("Log prior")}</dt><dd>{decimal(candidate.log_prior, 4)}</dd></div><div><dt>{t("Log channel")}</dt><dd>{decimal(candidate.scores.M1?.log_error_likelihood, 4)}</dd></div>
            {candidate.scores.M2 && <><div><dt>{t("Left bigram log")}</dt><dd>{decimal(candidate.scores.M2.left_log_probability,4)}</dd></div><div><dt>{t("Right bigram log")}</dt><dd>{decimal(candidate.scores.M2.right_log_probability,4)}</dd></div><div><dt>{t("Weighted context")}</dt><dd>{decimal(candidate.scores.M2.weighted_context,4)}</dd></div></>}</dl></>}
            <ScoreNote /><p className="muted note">{t("M2 uses the immediate neighbors. The same contextual term can lift one candidate and lower another in the ranking.")}</p></> :
            <><ol className="flow-list"><li><span>1</span><div><strong>{t("Normalize")}</strong><p>{t("Validate the observed English token.")}</p></div></li><li><span>2</span><div><strong>{t("Retrieve signatures")}</strong><p>{t("Find frozen vocabulary words with shared deletion signatures.")}</p></div></li><li><span>3</span><div><strong>{t("Verify exact distance")}</strong><p>{t("Keep the full set at distance one or two, then score the shared pool.")}</p></div></li></ol><ScoreNote /></>}
        </div>
      </section>
    </div>
    {action.error && <Problem>{action.error}</Problem>}
    {action.notice && <p className="muted" role="status">{t(action.notice)}</p>}
    {action.value && <section className="panel lower-panel"><PanelHeading title={t('Rankings for “{word}”', { word: action.value.observed })} detail={t(action.value.lexical_cache_hit ? '{time} ms · lexical cache hit' : '{time} ms · lexical scores computed', { time: decimal(action.value.duration_ms,1) })} />
      {lab && action.value.candidate_count > 0 && <div className="comparison-winners">{Object.entries(action.value.top3).map(([model, words]) => <div key={model}><ModelLabel id={model as ModelId} /> <span dir="auto">{words.join('  ·  ') || t('No finite scores')}</span></div>)}</div>}
      <CandidateTable result={action.value} onSelect={lab ? setChosen : undefined} forLab={lab} /></section>}
  </>
}
