import { createRoot } from 'react-dom/client'
import { lazy, Suspense, useEffect, useState } from 'react'
import { Activity, BookOpen, ChevronDown, FlaskConical, GitBranch, ListFilter, ScanLine, ScanText, ScrollText, Terminal } from 'lucide-react'
import { MotionConfig } from 'motion/react'
import '@fontsource-variable/manrope'
import '@fontsource/ibm-plex-mono/400.css'
import './styles.css'
import { Workspace, ComparisonPage } from './correction-pages'
import { Loading } from './components'
import { useResource } from './hooks'
import { request } from './api'
import type { Health, Models } from './api'

const Algorithm = lazy(() => import('./algorithm').then(module => ({ default: module.Algorithm })))
const Analytics = lazy(() => import('./research-pages').then(module => ({ default: module.Analytics })))
const ErrorAnalysis = lazy(() => import('./research-pages').then(module => ({ default: module.ErrorAnalysis })))
const Research = lazy(() => import('./research-pages').then(module => ({ default: module.Research })))

const sections = [
  { label: 'Workbench', items: [
    {id:'workspace', title:'Workspace', icon:ScanText}, {id:'model-lab', title:'Model lab', icon:FlaskConical},
    {id:'candidates', title:'Candidate explorer', icon:ListFilter}, {id:'algorithm', title:'Algorithm visualizer', icon:GitBranch},
  ] },
  { label: 'Research', items: [
    {id:'analytics', title:'Analytics', icon:Activity}, {id:'errors', title:'Error analysis', icon:ScrollText},
    {id:'research', title:'Research notes', icon:BookOpen},
  ] },
]
const pageOf = () => sections.flatMap(section=>section.items).find(item=>`#${item.id}`===window.location.hash)?.id ?? 'workspace'

export function App() {
  const [page,setPage] = useState(pageOf)
  const [health,setHealth] = useState<Health | null>(null)
  const [failed,setFailed] = useState(false)
  const [navOpen,setNavOpen] = useState(false)
  const models = useResource<Models>('/models')
  useEffect(() => {
    function change() {setPage(pageOf());setNavOpen(false);window.scrollTo(0,0)}
    window.addEventListener('hashchange',change)
    return () => window.removeEventListener('hashchange',change)
  }, [])
  useEffect(() => {
    const controller = new AbortController()
    async function refresh() {
      try {
        const result = await request<Health>('/health', { signal: controller.signal })
        if (!controller.signal.aborted) {setHealth(result);setFailed(false)}
      } catch {if (!controller.signal.aborted) {setHealth(null);setFailed(true)}}
    }
    void refresh()
    const timer = window.setInterval(refresh, 12_000)
    return () => {controller.abort();window.clearInterval(timer)}
  }, [])
  const active = sections.flatMap(group=>group.items).find(item=>item.id===page)!
  return <MotionConfig reducedMotion="user"><div className="app-frame">
    <a className="skip-link" href="#main" onClick={event=>{event.preventDefault();document.getElementById('main')?.focus()}}>Skip to content</a>
    <aside className={`sidebar ${navOpen?'nav-open':''}`} aria-label="Application navigation">
      <a href="#workspace" className="brand" aria-label="SpellContext workspace"><span className="brand-icon"><ScanLine size={25} strokeWidth={2.4}/><i /></span><span>Spell<span>Context</span><small>Spelling research lab</small></span></a>
      <button className="mobile-toggle icon-button" aria-expanded={navOpen} aria-controls="main-nav" aria-label="Toggle navigation" onClick={()=>setNavOpen(open=>!open)}><ChevronDown size={20}/></button>
      <nav id="main-nav">{sections.map(group=><div className="nav-group" key={group.label}><span>{group.label}</span>{group.items.map(item=><a href={`#${item.id}`} key={item.id} aria-current={page===item.id?'page':undefined} className={page===item.id?'active':''}><item.icon size={17}/>{item.title}</a>)}</div>)}</nav>
      <div className="side-bottom"><span className="side-dot" /><div><strong>Local inference</strong><small>M0 · M1 · M2</small></div></div>
    </aside>
    <div className="app-main">
      <div className="topbar"><div className="crumb"><active.icon size={16}/><span>{active.title}</span></div><div className="top-actions"><a href="/docs" target="_blank" rel="noreferrer"><Terminal size={15}/> API docs</a>
        <span className={`connection ${health?.models_ready?'online':failed?'offline':''}`} role="status"><i/>{health?.models_ready?'Models ready':failed?'API unavailable':'Connecting'}</span>
        {health?.model_mode === 'demo' && <span className="connection">Synthetic demo</span>}
        {health?.model_mode === 'reconstructed' && <span className="connection">Locally reconstructed</span>}</div></div>
      <main id="main" className="main-content" key={page} tabIndex={-1}>
        <Suspense fallback={<Loading label="Loading workspace"/>}>
          {page==='workspace'?<Workspace models={models.value}/>:page==='model-lab'?<ComparisonPage lab/>:page==='candidates'?<ComparisonPage lab={false}/>:page==='algorithm'?<Algorithm/>:page==='analytics'?<Analytics/>:page==='errors'?<ErrorAnalysis/>:<Research/>}
        </Suspense>
      </main>
    </div>
  </div></MotionConfig>
}

const root = document.getElementById('root')
if (root) createRoot(root).render(<App />)
