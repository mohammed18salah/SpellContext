import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CorrectionForm, Output } from '../src/components'
import { replaceToken, request } from '../src/api'
import type { Correction, Token } from '../src/api'

const token: Token = {index:0,text:'acress',normalized:'acress',start:2,end:8,sentence:0}

beforeEach(() => {
  vi.stubGlobal('fetch',vi.fn(async () => new Response(JSON.stringify({tokens:[token]}))))
})
afterEach(() => vi.unstubAllGlobals())

describe('correction form', () => {
  it('requires explicit token selection and invalidates it on edit', async () => {
    const submit = vi.fn()
    render(<CorrectionForm onSubmit={submit} onCancel={()=>{}} busy={false}/>)
    const action = screen.getByRole('button',{name:'Analyze selected token'})
    expect(action).toBeDisabled()
    fireEvent.click(await screen.findByRole('button',{name:'acress'}))
    expect(action).toBeEnabled()
    fireEvent.click(action)
    expect(submit).toHaveBeenCalledWith({mode:'context',text:'The farm has ten acress of land.',position:0})
    fireEvent.change(screen.getByLabelText('English sentence'),{target:{value:'I walked acress the street.'}})
    expect(action).toBeDisabled()
  })
  it('submits a word separately and offers request cancellation', () => {
    const submit = vi.fn(), cancel = vi.fn()
    const {rerender} = render(<CorrectionForm onSubmit={submit} onCancel={cancel} busy={false}/>)
    fireEvent.click(screen.getByRole('button',{name:'Isolated word'}))
    fireEvent.change(screen.getByLabelText('Observed spelling'),{target:{value:'speling'}})
    fireEvent.click(screen.getByRole('button',{name:'Analyze word'}))
    expect(submit).toHaveBeenCalledWith({mode:'word',word:'speling'})
    rerender(<CorrectionForm onSubmit={submit} onCancel={cancel} busy/>)
    fireEvent.click(screen.getByRole('button',{name:'Cancel'}))
    expect(cancel).toHaveBeenCalledOnce()
  })

  it('underlines unknown spans in the editor and clears stale marks on edit', async () => {
    const source = '😀acress.'
    const fetcher = vi.fn(async () => new Response(JSON.stringify({tokens:[token], unknown_indices:[0]})))
    vi.stubGlobal('fetch', fetcher)
    const {container} = render(<CorrectionForm markSpelling onSubmit={()=>{}} onCancel={()=>{}} busy={false}/>)
    const input = screen.getByLabelText('English sentence')
    fireEvent.change(input,{target:{value:source}})
    expect(await screen.findByRole('button',{name:/^acress$/})).toHaveAccessibleDescription('Possible misspelling')
    expect(container.querySelector('.spelling-overlay .spelling-underline')).toHaveTextContent('acress')
    expect(container.querySelector('.spelling-overlay')).toHaveTextContent(source)
    expect(input).toHaveValue(source)
    fireEvent.change(input,{target:{value:'😀acres.'}})
    expect(container.querySelector('.spelling-overlay .spelling-underline')).toBeNull()
  })
})

it('applies a suggestion only over the UTF-16 span', () => {
  expect(replaceToken('😀acress.', token, 'acres')).toBe('😀acres.')
})

it('renders a meaningful empty result', () => {
  const result: Correction = {mode:'word',original_input:'zzzz',observed:'zzzz',observed_in_vocabulary:false,
    selected_token:null,left_context:null,right_context:null,candidate_count:0,candidates:[],top3:{M0:[],M1:[]},
    status:'no_candidates',duration_ms:1,lexical_cache_hit:false}
  render(<Output result={result} />)
  expect(screen.getByText('No candidates found')).toBeInTheDocument()
})

it('explains a connection failure without inventing a result', async () => {
  vi.stubGlobal('fetch',vi.fn(async () => { throw new TypeError('network') }))
  await expect(request('/health')).rejects.toThrow('The local API could not be reached')
})
