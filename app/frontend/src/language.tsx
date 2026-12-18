import { createContext, useContext, useLayoutEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { arabic } from './messages-ar'

type Language = 'en' | 'ar'
type Values = Record<string, string | number>
type Translate = (message: string, values?: Values) => string

function translate(message: string, values: Values | undefined, language: Language) {
  const localized = language === 'ar' && Object.hasOwn(arabic, message) ? arabic[message] : message
  return localized.replace(/\{(\w+)\}/g, (placeholder, key: string) => {
    if (!values || !Object.hasOwn(values, key)) return placeholder
    return language === 'ar' ? '\u2068' + String(values[key]) + '\u2069' : String(values[key])
  })
}

const LanguageContext = createContext<{
  language: Language; setLanguage: (language: Language) => void; t: Translate
}>({ language: 'en', setLanguage: () => {}, t: (message, values) => translate(message, values, 'en') })

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState<Language>(() => {
    try {
      const saved = localStorage.getItem('spellcontext-language')
      if (saved === 'ar' || saved === 'en') return saved
    } catch { /* Storage may be disabled. */ }
    return /^ar(?:-|$)/i.test(navigator.language) ? 'ar' : 'en'
  })
  useLayoutEffect(() => {
    document.documentElement.lang = language
    document.documentElement.dir = language === 'ar' ? 'rtl' : 'ltr'
    document.title = translate('SpellContext · Spelling research workspace', undefined, language)
    try { localStorage.setItem('spellcontext-language', language) } catch { /* The current session still works. */ }
  }, [language])
  return <LanguageContext.Provider value={{ language, setLanguage, t: (message, values) => translate(message, values, language) }}>
    {children}
  </LanguageContext.Provider>
}

export const useLanguage = () => useContext(LanguageContext)
