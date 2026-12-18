import { createRoot } from 'react-dom/client'
import { lazy, Suspense, useEffect, useState } from 'react'
import { BookOpen, FlaskConical, ScanLine, ScanText, Terminal } from 'lucide-react'
import { MotionConfig } from 'motion/react'
import '@fontsource-variable/manrope'
import '@fontsource/ibm-plex-mono/400.css'
import './styles.css'
import { Workspace, ComparisonPage } from './correction-pages'
import { Loading } from './components'
import { useResource } from './hooks'
import { request } from './api'
import type { Health, Models } from './api'
import { LanguageProvider, useLanguage } from './language'

const Algorithm = lazy(() => import('./algorithm').then(module => ({ default: module.Algorithm })))
const Analytics = lazy(() => import('./research-pages').then(module => ({ default: module.Analytics })))
const ErrorAnalysis = lazy(() => import('./research-pages').then(module => ({ default: module.ErrorAnalysis })))
const Research = lazy(() => import('./research-pages').then(module => ({ default: module.Research })))

const sections = [
  { label: 'Workspace', icon: ScanText, pages: [{ id: 'workspace', label: 'Workspace' }] },
  { label: 'Model Lab', icon: FlaskConical, pages: [
    { id: 'model-lab', label: 'Comparison' },
    { id: 'candidates', label: 'Candidate explorer' },
    { id: 'algorithm', label: 'Algorithm visualizer' },
  ] },
  { label: 'Research', icon: BookOpen, pages: [
    { id: 'analytics', label: 'Analytics' },
    { id: 'errors', label: 'Error analysis' },
    { id: 'research', label: 'Research notes' },
  ] },
]
const pageOf = () => sections.flatMap(section => section.pages)
  .find(page => `#${page.id}` === window.location.hash)?.id ?? 'workspace'

export function App() {
  const { language, setLanguage, t } = useLanguage()
  const [page,setPage] = useState(pageOf)
  const [health,setHealth] = useState<Health | null>(null)
  const [failed,setFailed] = useState(false)
  const models = useResource<Models>('/models')
  useEffect(() => {
    function change() {setPage(pageOf());window.scrollTo(0,0)}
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
  const active = sections.find(section => section.pages.some(item => item.id === page)) ?? sections[0]
  return <MotionConfig reducedMotion="user"><div className="app-frame">
    <a className="skip-link" href="#main" onClick={event=>{event.preventDefault();document.getElementById('main')?.focus()}}>{t('Skip to content')}</a>
    <header className="app-header">
      <div className="topbar">
        <a href="#workspace" className="brand" dir="ltr" aria-label={t('SpellContext workspace')}>
          <span className="brand-icon"><ScanLine size={19} strokeWidth={2.2} aria-hidden="true" /></span>SpellContext
        </a>
        <nav className="primary-nav" aria-label={t('Primary')}>
          {sections.map(section => <a key={section.label} href={`#${section.pages[0].id}`}
            aria-current={section === active ? 'true' : undefined}>
            <section.icon size={17} aria-hidden="true" />{t(section.label)}
          </a>)}
        </nav>
        <div className="top-actions">
          <div className="connection-stack">
            <span className={`connection ${health?.models_ready?'online':failed?'offline':''}`} role="status">
              <i aria-hidden="true" />{t(health?.models_ready ? 'Models ready' : failed ? 'API unavailable' : 'Connecting')}
            </span>
            {health?.model_mode === 'demo' && <span className="model-mode">{t('Synthetic demo')}</span>}
            {health?.model_mode === 'reconstructed' && <span className="model-mode">{t('Locally reconstructed')}</span>}
          </div>
          <select className="language-select" aria-label={t('Interface language')} value={language}
            onChange={event => setLanguage(event.target.value === 'ar' ? 'ar' : 'en')}>
            <option value="en" lang="en">English</option>
            <option value="ar" lang="ar">العربية</option>
          </select>
          <a href="/docs" target="_blank" rel="noreferrer" aria-label={t('API docs')}><Terminal size={15} aria-hidden="true" /><span>{t('API docs')}</span></a>
        </div>
      </div>
    </header>
    {active.pages.length > 1 && <div className="subnav-band">
      <nav className="subnav" aria-label={t('{section} sections', { section: t(active.label) })}>
        {active.pages.map(item => <a key={item.id} href={`#${item.id}`}
          aria-current={page === item.id ? 'page' : undefined}>{t(item.label)}</a>)}
      </nav>
    </div>}
      <main id="main" className="main-content" key={page} tabIndex={-1}>
        <Suspense fallback={<Loading label="Loading workspace"/>}>
          {page==='workspace'?<Workspace models={models.value}/>:page==='model-lab'?<ComparisonPage lab/>:page==='candidates'?<ComparisonPage lab={false}/>:page==='algorithm'?<Algorithm/>:page==='analytics'?<Analytics/>:page==='errors'?<ErrorAnalysis/>:<Research/>}
        </Suspense>
      </main>
  </div></MotionConfig>
}

const root = document.getElementById('root')
if (root) createRoot(root).render(<LanguageProvider><App /></LanguageProvider>)
