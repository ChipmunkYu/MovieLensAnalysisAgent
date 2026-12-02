import { useEffect, useId, useLayoutEffect, useRef, useState, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'
import { api } from './api'
import type { AnalysisEnvelope } from './types'

type Node = { id: string; kind: string; entity_id: string; label: string; attributes: Record<string, unknown>; source: Record<string, unknown>; catalog_sources: Record<string, string> }
type Edge = { id: string; source: string; target: string; relation: string; rating?: number; timestamp?: number; provenance: Record<string, unknown>; input_path?: string; source_line?: number }
type Neighborhood = { kg_id: string; kg_version: string; focus: string; nodes: Node[]; edges: Edge[]; stats: Record<string, number>; suggested_user: number; truncated: boolean }
type Algorithm = { algorithm: string; status: string; elapsed_seconds: number; score_meaning?: string; metrics: Record<string, number | null>; evaluation_metrics?: Record<string, unknown>; ranking?: {movie_id: number; title: string; score: number; popularity_rank?: number; rank_difference?: number; evidence?: {movie_id: number; rating: number; weight: number; support?: number; genres?: string[]}[]}[]; communities?: {community_id: number; size: number; movies: number[]; representatives: number[]}[]; isolates?: number[]; subgraph?: {nodes: number[]; edges: {source: number; target: number; weight: number}[]; sampling?: {method:string;total_nodes:number;total_communities:number;selected_community_ids:number[];node_limit:number;community_limit:number}} }
type GraphResult = { projection_parameters?: {min_support:number;min_similarity:number;default_basis:string}; analysis_scope?: {kind:'all'|'genre';genre:null|string;movie_count:number}; phase?: string; evaluation?: {split:string;evaluated_users:number;eligible_users:number;k:number}; search_log?: {index:number;status:string;score?:number;error?:string;parameters:Record<string,unknown>;elapsed_seconds:number}[]; selection_reason?:string; resources?:Record<string,unknown>; selected_config?:Record<string,unknown>; kg_version: string; projection_version?: string; stats?: Record<string, number>; validation?: Record<string, boolean>; source?: Record<string, unknown>; parameters?: Record<string, unknown>; results?: Algorithm[]; movie_titles?: Record<string, string>; graph_stats?: {nodes: number; edges: number}; evaluation_status?: string; limitations?: string[] }
const names: Record<string, string> = {item_item_cf:'Item-Item 协同过滤',kg_content:'类型路径内容推荐',louvain:'Louvain 社区发现',spectral_kmeans:'谱 K-Means',global_pagerank:'全局 PageRank',topic_pagerank:'主题 PageRank'}
const propertyNames: Record<string,string> = {title:'电影标题',genres:'电影类型',gender:'性别（自填）',age:'年龄段（自填）',occupation:'职业（自填）',zip:'邮编（自填）',source_line:'原始目录行号',genre:'类型',input_data_version:'输入数据版本',t1:'训练截止时间戳',t2:'验证截止时间戳',split:'数据分区',kind:'关系性质',boundary_source:'时间边界来源',derived:'迭代二派生属性与来源'}
const colors: Record<string, string> = {user:'#7770bc',movie:'#318875',genre:'#c49a43'}
const labels: Record<string, string> = {users:'用户',movies:'电影',genres:'类型',rated_relations:'评分关系',genre_relations:'类型关系',excluded_movies:'缺少目录的电影',missing_user_metadata:'缺少用户元数据',candidate_count:'候选电影',modularity:'模块度',score_sum:'概率总和',seed_count:'种子节点'}
const fmt = (n: number | null) => n == null ? '未定义' : Number.isInteger(n) ? n.toLocaleString('zh-CN') : n.toFixed(6)
async function get<T>(path: string): Promise<T> {
  const response = await fetch(api.resolveUrl(path))
  const body = await response.json()
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : '图谱读取失败')
  return body
}

export function GraphStatus({ onPrompt }: {onPrompt: (text: string) => void}) {
  const [status, setStatus] = useState<AnalysisEnvelope>()
  const [error, setError] = useState('')
  const [browser, setBrowser] = useState(false)
  const [focus, setFocus] = useState<{kgId?: string; kind?: string; query?: string}>()
  const refresh = () => get<AnalysisEnvelope>('/api/kg/status').then(value => {setStatus(value);setError('')}).catch(e => setError(String(e)))
  useEffect(() => { void refresh(); const timer = window.setInterval(refresh, 10000); return () => window.clearInterval(timer) }, [])
  useEffect(() => { const open = (event: Event) => {setFocus((event as CustomEvent).detail);setBrowser(true)}; window.addEventListener('open-graph', open); return () => window.removeEventListener('open-graph', open) }, [])
  const result = status?.result as unknown as GraphResult | undefined
  return <><div className="kg-status"><div><b><i className={`status-light ${status?.status === 'succeeded' ? '' : 'busy'}`} /> {status?.status === 'succeeded' ? '知识图谱已校验' : '知识图谱尚未就绪'}</b><small>{error || (result ? `${result.kg_version} · ${result.stats?.rated_relations?.toLocaleString() ?? '—'} 条训练期评分` : '先完成图谱构建，随后在对话中开展实验。')}</small></div><div><button onClick={() => {setFocus(undefined);setBrowser(true)}} disabled={status?.status !== 'succeeded'}>浏览图谱</button><button onClick={() => onPrompt('构建知识图谱')}>构建图谱</button><button onClick={refresh}>刷新</button></div></div>{browser && <div className="kg-overlay" role="dialog" aria-modal="true" aria-label="知识图谱浏览器" onKeyDown={e => { if (e.key === 'Escape') setBrowser(false) }}><header><h2>知识图谱浏览器</h2><button autoFocus onClick={() => setBrowser(false)}>返回对话 ×</button></header><GraphBrowser kgId={focus?.kgId ?? status?.id} initialKind={focus?.kind} initialQuery={focus?.query} /></div>}</>
}

const movieGenres: Record<string, string> = {Action:'动作',Adventure:'冒险',Animation:'动画',"Children's":'儿童',Comedy:'喜剧',Crime:'犯罪',Documentary:'纪录片',Drama:'剧情',Fantasy:'奇幻','Film-Noir':'黑色电影',Horror:'恐怖',Musical:'歌舞',Mystery:'悬疑',Romance:'爱情','Sci-Fi':'科幻',Thriller:'惊悚',War:'战争',Western:'西部'}

function CommunityScopePicker({anchor, id, disabled, onClose}: {anchor:HTMLButtonElement;id:string;disabled:boolean;onClose:()=>void}) {
  const panel = useRef<HTMLDivElement>(null)
  const [step, setStep] = useState<'scope'|'genre'>('scope')
  const [genre, setGenre] = useState('Action')
  const [clusters, setClusters] = useState(5)
  const [position, setPosition] = useState({left:8,bottom:8,width:192,maxHeight:200})
  useLayoutEffect(() => {
    const place = () => {
      // Keep the entire action group clear, including buttons in preceding rows.
      const group = anchor.parentElement!.getBoundingClientRect()
      const viewport = window.visualViewport
      const viewLeft = viewport?.offsetLeft ?? 0, viewTop = viewport?.offsetTop ?? 0
      const viewWidth = viewport?.width ?? window.innerWidth, viewHeight = viewport?.height ?? window.innerHeight
      const width = Math.min(192, viewWidth - 16)
      const anchorRect = anchor.getBoundingClientRect()
      const clampLeft = (left:number) => Math.max(viewLeft + 8, Math.min(left, viewLeft + viewWidth - width - 8))
      const preferredLeft = clampLeft(anchorRect.left)
      const obstacles = [group, ...[...document.querySelectorAll<HTMLElement>('button, .topbar, .kg-status')]
        .filter(element => !panel.current?.contains(element)).map(element => element.getBoundingClientRect())]
        .filter(rect => rect.width && rect.height)
      const height = (panel.current?.scrollHeight ?? 200) + 2
      const spaces: {left:number;top:number;bottom:number}[] = []
      // Search the gaps between controls, not just the space after the last one.
      for (const left of new Set([preferredLeft, ...obstacles.flatMap(rect => [clampLeft(rect.left-width-8), clampLeft(rect.right+8)])])) {
        let top = viewTop + 8
        const blocked = obstacles.filter(rect => rect.left < left+width+8 && rect.right > left-8)
          .sort((a,b) => a.top-b.top)
        for (const rect of blocked) {
          const bottom = Math.min(rect.top-8, viewTop+viewHeight-8)
          if (bottom > top) spaces.push({left,top,bottom})
          top = Math.max(top, rect.bottom+8)
        }
        if (top < viewTop+viewHeight-8) spaces.push({left,top,bottom:viewTop+viewHeight-8})
      }
      const distance = (space:typeof spaces[number]) => Math.max(0, group.top-space.bottom, space.top-group.bottom) + Math.abs(space.left-preferredLeft)
      const fitting = spaces.filter(space => space.bottom-space.top >= height)
      const space = fitting.length ? fitting.sort((a,b) => distance(a)-distance(b))[0]
        : spaces.sort((a,b) => (b.bottom-b.top)-(a.bottom-a.top))[0]
      if (!space) return
      const ceiling = space.bottom <= group.top ? space.bottom : Math.min(space.bottom, space.top+height)
      setPosition({left:space.left,width,bottom:window.innerHeight-ceiling,maxHeight:space.bottom-space.top})
    }
    place()
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    window.visualViewport?.addEventListener('resize', place)
    window.visualViewport?.addEventListener('scroll', place)
    return () => {
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
      window.visualViewport?.removeEventListener('resize', place)
      window.visualViewport?.removeEventListener('scroll', place)
    }
  }, [anchor, onClose, step])
  useEffect(() => { if (disabled) onClose() }, [disabled, onClose])
  useEffect(() => {
    panel.current?.querySelector<HTMLElement>('select, button')?.focus({preventScroll:true})
  }, [step])
  useEffect(() => {
    const outside = (event: Event) => {
      const target = event.target as globalThis.Node
      if (!panel.current?.contains(target) && !anchor.contains(target)) onClose()
    }
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); onClose(); anchor.focus({preventScroll:true}) }
    }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('focusin', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [anchor, onClose])
  function submit(scope:'all'|'genre') {
    if (disabled) return
    onClose()
    anchor.focus({preventScroll:true})
    window.dispatchEvent(new CustomEvent('graph-experiment', {detail:{kind:'mining',title:scope==='all'?'发现电影社区 · 全部电影':`发现电影社区 · ${movieGenres[genre]} · ${clusters} 个社区`,parameters:{analysis_scope:scope,scope_genre:scope==='genre'?genre:null,n_clusters:scope==='genre'?clusters:5}}}))
  }
  return createPortal(<div ref={panel} id={id} className="community-scope-picker" role="dialog" aria-label="电影社区分析范围" style={position} onKeyDown={event => {
    if (step !== 'scope' || !['ArrowDown','ArrowUp','Home','End'].includes(event.key)) return
    event.preventDefault()
    const buttons = [...panel.current!.querySelectorAll('button')]
    const index = buttons.indexOf(document.activeElement as HTMLButtonElement)
    buttons[event.key==='Home'?0:event.key==='End'?buttons.length-1:(index+(event.key==='ArrowDown'?1:-1)+buttons.length)%buttons.length]?.focus()
  }}><div className="community-scope-heading">{step==='scope'?'选择分析范围':'指定类型'}</div>{step==='scope'?<div className="community-scope-options"><button type="button" disabled={disabled} onClick={()=>submit('all')}>全部电影 <span>直接运行 ↗</span></button><button type="button" disabled={disabled} onClick={()=>setStep('genre')}>指定类型 <span>›</span></button></div>:<form onSubmit={event=>{event.stopPropagation();event.preventDefault();submit('genre')}}><label>电影类型<select value={genre} onChange={event=>setGenre(event.target.value)} disabled={disabled}>{Object.entries(movieGenres).map(([value,label])=><option key={value} value={value}>{label}</option>)}</select></label><label>社区数量<select value={clusters} onChange={event=>setClusters(Number(event.target.value))} disabled={disabled}>{Array.from({length:19},(_,index)=>index+2).map(value=><option key={value} value={value}>{value} 个社区</option>)}</select></label><div className="community-scope-footer"><button type="button" onClick={()=>setStep('scope')}>返回</button><button type="submit" disabled={disabled}>开始分析 ↗</button></div></form>}</div>, document.body)
}

export function GraphSuggestions({ onPrompt, compact = false, disabled = false, currentUser, currentTopic = 'Drama' }: {onPrompt: (text: string) => void;compact?:boolean;disabled?:boolean;currentUser?:number;currentTopic?:string}) {
  const [user, setUser] = useState<number>()
  const [communityAnchor, setCommunityAnchor] = useState<HTMLButtonElement>()
  const pickerId = useId()
  useEffect(() => { if(user) return; let live = true; const refresh = () => get<Neighborhood>('/api/kg/neighborhood').then(g => {if(live)setUser(g.suggested_user)}).catch(() => {}); void refresh(); const timer=window.setInterval(refresh,15000); return () => {live=false;window.clearInterval(timer)} }, [user])
  const selectedUser = currentUser ?? user
  return <><div className={compact?'graph-quick-actions':'graph-suggestions'} aria-label={compact?'继续探索':'预设问题'}>{compact&&<small>继续探索</small>}{[
    ['电影推荐', '对照两种算法，查看排序与推荐路径。', `为用户 ${selectedUser ?? '请填写用户ID'} 推荐10部电影，排除恐怖片`],
    ['电影社区', '发现社区、代表电影与关联结构。', '发现电影社区，5个社区'],
    ['节点重要性', '对照全局与主题 PageRank。', `分析电影节点重要性，主题 ${currentTopic}`],
    ['知识图谱', '浏览用户、电影、类型和真实关系。', '查看知识图谱'],
    ['分类', '预测用户对电影给出高分的可能性。', `预测用户 ${selectedUser ?? '请填写用户ID'} 是否喜欢电影 858`],
    ['用户聚类', '查看训练期用户画像与群体。', `用户 ${selectedUser ?? '请填写用户ID'} 属于哪个群体`],
    ['数据清洗', '执行清洗并对照五维质量。', '请使用默认规则清洗并对比五维评分'],
  ].filter((_,index)=>!compact||index<4).map(([title,detail,prompt]) => <button type="button" disabled={disabled} key={title} title={detail} aria-haspopup={title==='电影社区'?'dialog':undefined} aria-expanded={title==='电影社区'?!!communityAnchor:undefined} aria-controls={title==='电影社区'&&communityAnchor?pickerId:undefined} onClick={event => title==='电影社区'?setCommunityAnchor(communityAnchor?undefined:event.currentTarget):onPrompt(prompt)}><b>{title}</b>{!compact&&<><span>{detail}</span><span aria-hidden="true">↗</span></>}</button>)}{!compact&&<small>电影社区选择范围后直接运行；其他问题会填入输入框，可修改后发送。</small>}</div>{communityAnchor&&<CommunityScopePicker anchor={communityAnchor} id={pickerId} disabled={disabled} onClose={()=>setCommunityAnchor(undefined)}/>}</>
}

export function GraphBrowser({kgId,initialKind,initialQuery}: {kgId?: string;initialKind?:string;initialQuery?:string}) {
  const [graph, setGraph] = useState<Neighborhood>()
  const [kind, setKind] = useState(initialKind??'user'), [query, setQuery] = useState(initialQuery??'')
  const [limit, setLimit] = useState(45), [rating, setRating] = useState(1)
  const [selection, setSelection] = useState<Node | Edge>()
  const [busy, setBusy] = useState(false), [error, setError] = useState('')
  const [scale, setScale] = useState(1), [offset,setOffset] = useState({x:0,y:0})
  const [drag,setDrag] = useState<{x:number;y:number;ox:number;oy:number}>()
  async function load(entity=kind, value=query, expand=false) {
    setBusy(true);setError('')
    try {
      const params = new URLSearchParams({kind:entity,query:value,limit:String(limit),min_rating:String(rating),...(kgId?{kg_id:kgId}:{})})
      const next = await get<Neighborhood>(`/api/kg/neighborhood?${params}`)
      setGraph(current => {
        if (!expand || !current || current.kg_version !== next.kg_version) return next
        const nodes = [...new Map([...next.nodes,...current.nodes].map(n=>[n.id,n])).values()].slice(0,limit)
        const ids = new Set(nodes.map(n=>n.id))
        const edges = [...new Map([...current.edges,...next.edges].map(e=>[e.id,e])).values()].filter(e=>ids.has(e.source)&&ids.has(e.target))
        return {...next,nodes,edges,truncated:next.truncated || nodes.length >= limit}
      })
      setSelection(undefined)
      if (!expand) {setScale(1);setOffset({x:0,y:0})}
    } catch(e) {setError(String(e))} finally {setBusy(false)}
  }
  useEffect(() => { setKind(initialKind??'user');setQuery(initialQuery??'');void load(initialKind??'user',initialQuery??'') }, [kgId,initialKind,initialQuery])
  const positions = new Map<string,{x:number;y:number}>()
  for (const [column, entity] of ['user','movie','genre'].entries()) {
    const nodes = graph?.nodes.filter(n=>n.kind===entity) ?? []
    nodes.forEach((node,index) => positions.set(node.id,{x:90+column*310,y:55+(index+1)*500/(nodes.length+1)}))
  }
  const move = (event: PointerEvent<SVGSVGElement>) => {if(drag)setOffset({x:drag.ox+(event.clientX-drag.x),y:drag.oy+(event.clientY-drag.y)})}
  const isNode = selection && 'kind' in selection
  return <section className="graph-browser"><form className="kg-controls" onSubmit={e=>{e.preventDefault();void load()}}><label>实体<select value={kind} onChange={e=>setKind(e.target.value)}><option value="user">用户</option><option value="movie">电影</option><option value="genre">类型</option></select></label><label className="kg-query">编号、电影标题或类型<input value={query} onChange={e=>setQuery(e.target.value)} placeholder="留空浏览训练期活跃用户" /></label><label>节点上限<select value={limit} onChange={e=>setLimit(Number(e.target.value))}>{[30,45,65,100].map(n=><option key={n}>{n}</option>)}</select></label><label>最低评分<select value={rating} onChange={e=>setRating(Number(e.target.value))}>{[1,2,3,4,5].map(n=><option key={n} value={n}>{n} 分</option>)}</select></label><button disabled={busy}>{busy?'读取中…':'定位节点'}</button><button type="button" onClick={()=>{setQuery('');void load('user','')}} disabled={busy}>图谱概览</button></form>
    {error && <p role="alert" className="kg-error">{error}</p>}
    <div className="kg-legend"><span>当前 {graph?.nodes.length ?? 0} 个节点 · {graph?.edges.length ?? 0} 条真实关系{graph?.truncated?' · 已截取局部图，可定位或展开节点':''}</span><div>{Object.entries(colors).map(([entity,color])=><span key={entity}><i style={{background:color}} />{({user:'用户',movie:'电影',genre:'类型'})[entity]}</span>)}</div></div>
    <div className="kg-canvas-layout"><div className="kg-canvas"><div className="kg-tools"><button onClick={()=>setScale(s=>Math.min(3,s+.2))} aria-label="放大">＋</button><button onClick={()=>setScale(s=>Math.max(.4,s-.2))} aria-label="缩小">−</button><button onClick={()=>{setScale(1);setOffset({x:0,y:0})}}>重置视图</button></div><svg viewBox="0 0 940 600" role="img" aria-label="用户、电影和类型的真实关系图" onPointerDown={e=>{if(e.target===e.currentTarget){e.currentTarget.setPointerCapture(e.pointerId);setDrag({x:e.clientX,y:e.clientY,ox:offset.x,oy:offset.y})}}} onPointerMove={move} onPointerUp={()=>setDrag(undefined)} onPointerCancel={()=>setDrag(undefined)} onWheel={e=>setScale(s=>Math.max(.4,Math.min(3,s+(e.deltaY<0?.1:-.1))))}>
      <g transform={`translate(${offset.x} ${offset.y}) scale(${scale})`}>{['用户','电影','类型'].map((label,i)=><text key={label} x={90+i*310} y="28" className="kg-column-label">{label}</text>)}{graph?.edges.map(edge=>{const a=positions.get(edge.source),b=positions.get(edge.target);return a&&b?<g key={edge.id} role="button" tabIndex={0} aria-label={`${edge.source} ${edge.relation} ${edge.target}`} onClick={()=>setSelection(edge)} onKeyDown={e=>{if(e.key==='Enter')setSelection(edge)}}><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={selection?.id===edge.id?'#185c49':'#c6d2cc'} strokeWidth={selection?.id===edge.id?3:1} /><line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth="8" /><title>{edge.relation}{edge.rating?` · ${edge.rating}分`:''}</title></g>:null})}{graph?.nodes.map(node=>{const p=positions.get(node.id)!;return <g key={node.id} className="kg-node" transform={`translate(${p.x} ${p.y})`} role="button" tabIndex={0} aria-label={node.label} onClick={()=>setSelection(node)} onDoubleClick={()=>void load(node.kind,String(node.entity_id),true)} onKeyDown={e=>{if(e.key==='Enter')setSelection(node)}}><circle r={node.id===selection?.id?9:6} fill={colors[node.kind]} stroke={node.id===graph.focus?'#203c33':'white'} strokeWidth="2"/><text x="13" y="4">{node.label.length>22?node.label.slice(0,22)+'…':node.label}</text><title>{node.label}</title></g>})}</g></svg><small>拖动空白处平移 · 滚轮或按钮缩放 · 点击查看详情 · 双击节点展开</small></div>
      <aside className="kg-inspector"><h4>实体与关系详情</h4>{selection?<><b>{isNode?(selection as Node).label:(selection as Edge).relation}</b>{isNode?<><p>{selection.id}</p><dl>{Object.entries((selection as Node).attributes).map(([key,value])=><div key={key}><dt>{propertyNames[key]??key}</dt><dd>{Array.isArray(value)&&value.every(v=>typeof v==='string')?value.join('、'):typeof value==='object'?JSON.stringify(value):String(value)}</dd></div>)}</dl><button disabled={busy} onClick={()=>void load((selection as Node).kind,String((selection as Node).entity_id),true)}>展开关联</button></>:<><p>{(selection as Edge).source} → {(selection as Edge).target}</p>{(selection as Edge).rating!=null&&<p>真实评分：{(selection as Edge).rating} 分</p>}{(selection as Edge).timestamp&&<p>评分时间：{new Date((selection as Edge).timestamp!*1000).toISOString()}</p>}<p>来源：{(selection as Edge).input_path}</p>{(selection as Edge).source_line&&<p>目录行号：{(selection as Edge).source_line}</p>}</>}<h4>数据来源</h4>{isNode&&<p>目录文件：{(selection as Node).catalog_sources?.[(selection as Node).kind==='user'?'users':'movies']}</p>}<dl>{Object.entries(isNode?(selection as Node).source:(selection as Edge).provenance).map(([key,value])=><div key={key}><dt>{propertyNames[key]??key}</dt><dd>{String(value)}</dd></div>)}</dl></>:<p>选择节点或关系，查看属性、评分和数据来源。</p>}<h4>当前图谱</h4><p>{graph?.kg_version}</p><p>仅展示训练期评分关系。局部视图不代表全图。</p></aside></div>
  </section>
}

export function GraphCards({analysis}: {analysis: AnalysisEnvelope}) {
  const result = analysis.result as unknown as GraphResult | undefined
  const title = ({graph_build:'知识图谱',graph_recommendation:'电影推荐',graph_mining:'电影社区', 'graph_link-analysis':'节点重要性',graph_validation:'验证期评价',graph_tuning:'参数搜索',graph_freeze:'配置冻结',graph_test:'最终测试'} as Record<string,string>)[analysis.task_type] ?? '图分析'
  const [error,setError] = useState('')
  const rankings = result?.results?.map(r=>new Set(r.ranking?.map(m=>m.movie_id) ?? [])) ?? []
  const overlap = rankings.length===2 && rankings[0].size && rankings[1].size ? [...rankings[0]].filter(id=>rankings[1].has(id)).length : null
  return <section className="graph-result" id={`graph-result-${analysis.id}`}><header><span>迭代三 · 实际执行结果</span><h2>{title}</h2><p>{analysis.status==='succeeded'?'执行完成':analysis.status==='failed'?'执行失败':analysis.status==='queued'?'已排队，等待 Worker':'正在计算，请稍候'}</p><small>任务 {analysis.id}</small></header>{analysis.error&&<p className="kg-error" role="alert">{analysis.error}</p>}{!['succeeded','failed'].includes(analysis.status)&&<p role="status">页面会自动更新。{analysis.stage ? `当前阶段：${analysis.stage}。` : ''}等待较久时，请确认后端 Worker 正在运行。</p>}{result&&<><ExperimentActions analysis={analysis} result={result}/><div className="kg-provenance"><b>共同数据基础</b><span>{result.kg_version}</span>{result.projection_version&&<span>{result.projection_version}</span>}{result.graph_stats&&<span>{result.graph_stats.nodes.toLocaleString()} 个节点 · {result.graph_stats.edges.toLocaleString()} 条投影边</span>}</div>{analysis.task_type==='graph_build'?<><div className="kg-stat-grid">{Object.entries(result.stats??{}).map(([key,value])=><div key={key}><small>{labels[key]??key}</small><b>{fmt(value)}</b></div>)}</div><p>校验：{Object.entries(result.validation??{}).map(([key,value])=>`${key} ${value?'✓':'失败'}`).join(' · ')}</p><GraphBrowser kgId={analysis.id}/></>:<>
      {result.projection_parameters&&<p className="kg-comparison">构边门槛：共同高分用户 ≥ {result.projection_parameters.min_support} 人，余弦关联强度 ≥ {result.projection_parameters.min_similarity}。<br/>{result.projection_parameters.default_basis}</p>}
      {result.analysis_scope&&<p className="kg-comparison">分析范围：{result.analysis_scope.kind==='all'?'全部电影':`指定类型 · ${movieGenres[result.analysis_scope.genre??'']??result.analysis_scope.genre}`} · 实际范围 {result.analysis_scope.movie_count.toLocaleString('zh-CN')} 部电影{result.graph_stats&&` · ${result.graph_stats.nodes.toLocaleString('zh-CN')} 个节点 · ${result.graph_stats.edges.toLocaleString('zh-CN')} 条边`}</p>}
      {overlap!==null&&<p className="kg-comparison">两种算法返回名单中有 {overlap} 部电影相同（各返回 {rankings.map(r=>r.size).join(' / ')} 部）。分数含义按算法分别说明。</p>}
      <div className="kg-algorithms">{result.results?.map(algorithm=><article key={algorithm.algorithm}><h3>{names[algorithm.algorithm]??algorithm.algorithm}</h3><p>耗时 {algorithm.elapsed_seconds.toFixed(3)} 秒{algorithm.status==='INSUFFICIENT_CANDIDATES'?' · 过滤后候选不足，展示实际数量':''}</p><div className="kg-metrics">{Object.entries(algorithm.metrics).map(([key,value])=><span key={key}>{labels[key]??key}<b>{fmt(value)}</b></span>)}</div>{algorithm.evaluation_metrics&&<details open><summary>离线评价</summary><dl>{Object.entries(algorithm.evaluation_metrics).map(([key,value])=><div key={key}><dt>{key}</dt><dd>{typeof value==='object'?JSON.stringify(value):String(value??'未定义')}</dd></div>)}</dl></details>}{algorithm.ranking&&<><p>{algorithm.score_meaning}</p><table><thead><tr><th>名次 / 电影</th><th>关联分数</th></tr></thead><tbody>{algorithm.ranking.map((movie,index)=><tr key={movie.movie_id}><td><b>{index+1}. {movie.title}</b><small>MovieID {movie.movie_id}</small>{movie.evidence&&<details><summary>查看图谱路径与依据（{movie.evidence.length}）</summary>{movie.evidence.map(e=><div className="kg-path" key={e.movie_id}><p>用户 {String(result.parameters?.user_id)} → 历史电影 {result.movie_titles?.[String(e.movie_id)]??e.movie_id}（{e.rating} 分）{e.genres?` → 类型 ${e.genres.join(' / ')} → `:' → 共同高分投影 → '}{movie.title}</p><small>相似度 {e.weight.toFixed(6)}{e.support!=null?` · 共同高分用户 ${e.support} 人`:''}</small></div>)}<button onClick={()=>window.dispatchEvent(new CustomEvent('open-graph',{detail:{kgId:result.parameters?.kg_id,kind:'movie',query:String(movie.movie_id)}}))}>打开图谱核验</button></details>}</td><td>{movie.score.toFixed(6)}{movie.popularity_rank!=null&&<small>热度名次 {movie.popularity_rank}<br/>排名差 {movie.rank_difference}</small>}</td></tr>)}</tbody></table></>}{algorithm.communities&&<><p>共 {algorithm.communities.length} 个社区 · {algorithm.isolates?.length??0} 个孤立节点</p>{algorithm.communities.map(c=><details key={c.community_id}><summary>社区 {c.community_id+1} · {c.size} 部电影</summary><p>代表电影：{c.representatives.map(id=>result.movie_titles?.[String(id)]??id).join('、')}</p><p>成员 ID：{c.movies.join('、')}</p><button type="button" onClick={()=>window.dispatchEvent(new CustomEvent('graph-experiment',{detail:{kind:'link-analysis',title:`分析社区 ${c.community_id+1} 的节点重要性`,parameters:{kg_id:result.parameters?.kg_id,target_task:'link-analysis',topic_kind:'community',community_task_id:analysis.id,community_algorithm:algorithm.algorithm,community_id:c.community_id}}}))}>分析该社区节点重要性</button></details>)}{algorithm.subgraph&&<CommunityGraph algorithm={algorithm}/>}</>}</article>)}</div><details><summary>本次实际参数</summary><dl>{Object.entries(result.parameters??{}).filter(([key])=>!['input_path'].includes(key)).map(([key,value])=><div key={key}><dt>{propertyNames[key]??key}</dt><dd>{String(value??'未指定')}</dd></div>)}</dl></details><p className="kg-note">{result.evaluation ? `${result.evaluation.split === 'test' ? '测试期' : '验证期'} · 实际评价 ${result.evaluation.evaluated_users} / ${result.evaluation.eligible_users} 位符合条件用户 · K=${result.evaluation.k}。` : '本次未进行离线效果评价；结构指标与排序分数不等于准确率。'}</p></>}{result.search_log&&<details open><summary>参数搜索轨迹</summary><p>{result.selection_reason}</p><table><thead><tr><th>配置</th><th>状态</th><th>选优分数</th><th>耗时</th></tr></thead><tbody>{result.search_log.map(row=><tr key={row.index}><td>{JSON.stringify(row.parameters)}</td><td>{row.status}{row.error}</td><td>{row.score?.toFixed(6)??'无有效指标'}</td><td>{row.elapsed_seconds.toFixed(2)}s</td></tr>)}</tbody></table></details>}{result.phase==='freeze'&&<p>配置已冻结，最终测试只允许认领一次。重复提交将被服务器拒绝。</p>}{result.resources&&<details><summary>资源统计与口径</summary><pre>{JSON.stringify(result.resources,null,2)}</pre></details>}{result.limitations?.map(text=><p className="kg-note" key={text}>{text}</p>)}</>}{analysis.artifacts?.map(a=><a className="kg-download" key={a.name} href={api.resolveUrl(a.download_url??`/api/graph/tasks/${analysis.id}/artifacts/${a.name}`)} download>下载 {a.name}</a>)}<button className="kg-download" onClick={()=>{setError('');try{const blob=new Blob([JSON.stringify(analysis,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download=`${analysis.id}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}catch(e){setError(String(e))}}}>导出本次记录</button>{error&&<p role="alert">{error}</p>}</section>
}

function CommunityGraph({algorithm}: {algorithm:Algorithm}) {
  const graph=algorithm.subgraph!
  const positions=new Map(graph.nodes.map((id,i)=>[id,{x:180+140*Math.cos(i*2*Math.PI/graph.nodes.length),y:170+140*Math.sin(i*2*Math.PI/graph.nodes.length)}]))
  return <figure className="kg-community"><svg viewBox="0 0 360 340" aria-label="电影社区的真实投影子图">{graph.edges.map(e=>{const a=positions.get(e.source)!,b=positions.get(e.target)!;return <line key={`${e.source}:${e.target}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#ccd8d1"/>})}{graph.nodes.map(id=>{const p=positions.get(id)!,c=algorithm.communities?.findIndex(c=>c.movies.includes(id))??0;return <g key={id}><circle cx={p.x} cy={p.y} r="5" fill={`hsl(${c*77%360} 40% 45%)`}/><text x={p.x+6} y={p.y} fontSize="9">{id}</text></g>})}</svg><figcaption>{graph.sampling?<>代表性局部图 · 展示 {graph.sampling.selected_community_ids.length}/{graph.sampling.total_communities} 个社区、{graph.nodes.length}/{graph.sampling.total_nodes} 个节点、{graph.edges.length} 条真实关系<br/>{graph.sampling.method}<br/>仅用于展示，完整社区名单及指标未截取；孤立节点不参与社区取样。</>:<>实际投影局部 · {graph.nodes.length} 个节点</>} · 颜色表示本算法社区</figcaption></figure>
}

function ExperimentActions({analysis,result}: {analysis:AnalysisEnvelope;result:GraphResult}) {
 const phase=result.phase
 const parameters=result.parameters??analysis.parameters??{}
 const target=['graph_recommendation','graph_mining','graph_link-analysis'].includes(analysis.task_type)?analysis.task_type.replace('graph_',''):String(parameters.target_task??'recommendation')
 const [maxUsers,setMaxUsers]=useState(Number(parameters.max_users??20))
 const [values,setValues]=useState(target==='mining'?'0.5,1,2':target==='link-analysis'?'0.8,0.9,0.95':'10,20,30')
 const [error,setError]=useState('')
 if(analysis.status!=='succeeded'||analysis.task_type==='graph_build'||phase==='test')return null
 const actions=phase==='freeze'?[['test','执行最终测试']]:[['validation','验证期评价'],['tuning','搜索参数'],...((phase==='validation'||phase==='tuning')&&result.selected_config?[['freeze','冻结选定配置']]:[])]
 const searchKey=target==='mining'?'resolution':target==='link-analysis'?'alpha':'min_support'
 function execute(kind:string,title:string) {
   setError('')
   const numbers=values.split(/[,，]/).map(v=>Number(v.trim()))
   if(!Number.isInteger(maxUsers)||maxUsers<1||maxUsers>10000){setError('评价人数须为 1–10000 的整数');return}
   if(kind==='tuning'&&(!numbers.length||numbers.length>12||numbers.some(v=>!Number.isFinite(v)||v<=0))){setError('请输入最多12个有效正数，以逗号分隔');return}
   window.dispatchEvent(new CustomEvent('graph-experiment',{detail:{kind,title,parameters:{...parameters,target_task:target,source_task_id:analysis.id,max_users:maxUsers,grid:kind==='tuning'?numbers.map(value=>({[searchKey]:value})):[]}}}))
 }
 return <div className="kg-experiment-actions">{phase!=='freeze'&&<div><label>评价用户上限 <input aria-label="评价用户上限" type="number" min="1" max="10000" value={maxUsers} onChange={e=>setMaxUsers(Number(e.target.value))}/></label><label>搜索 {searchKey} <input aria-label="参数搜索候选值" value={values} onChange={e=>setValues(e.target.value)}/></label></div>}{actions.map(([kind,title])=><button type="button" key={kind} onClick={()=>execute(kind,title)}>{title}</button>)}<small>{phase==='freeze'?'最终测试采用冻结的参数和人数上限。':'评价只对固定队列计算指标。冻结采用上次成功评价参数，修改后请先重新评价。'}</small>{error&&<p role="alert">{error}</p>}</div>
}
