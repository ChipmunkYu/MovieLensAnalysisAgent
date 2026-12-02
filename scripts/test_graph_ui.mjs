// Browser contract test. Fixtures are served only by this test, never by the app.
import { chromium } from '../frontend/node_modules/playwright/index.mjs'
import assert from 'node:assert/strict'

const source = {input_data_version:'test-clean',t1:50,t2:150,split:'train'}
const nodes = [
  {id:'user:1',kind:'user',entity_id:'1',label:'用户 1',attributes:{age:'25'}},
  {id:'movie:1',kind:'movie',entity_id:'1',label:'Test Movie',attributes:{genres:['Drama']}},
  {id:'genre:Drama',kind:'genre',entity_id:'Drama',label:'Drama',attributes:{genre:'Drama'}},
].map(n=>({...n,source,catalog_sources:{movies:'movies.dat',users:'users.dat'}}))
const neighborhood = {kg_id:'kg-test',kg_version:'kg-fixture',focus:'user:1',nodes,edges:[
  {id:'rated:1:1',source:'user:1',target:'movie:1',relation:'RATED',rating:5,timestamp:10,provenance:source,input_path:'clean.dat'},
  {id:'genre:1:Drama',source:'movie:1',target:'genre:Drama',relation:'HAS_GENRE',provenance:source,input_path:'movies.dat',source_line:1},
],stats:{users:1,movies:1,genres:1,rated_relations:1},suggested_user:1,truncated:false}
const ready = {id:'kg-test',task_type:'graph_build',status:'succeeded',result:{kg_version:'kg-fixture',stats:neighborhood.stats,validation:{training_only:true}}}
const tasks = new Map()
const calls = []
console.log('Launching browser');
const browser = await chromium.launch({headless:true,channel:'chrome',timeout:20000})
console.log('Browser ready')
try {
  const page = await browser.newPage({viewport:{width:1440,height:1000}})
  await page.route('https://fonts.googleapis.com/**', route=>route.abort())
  await page.route('https://fonts.gstatic.com/**', route=>route.abort())
  const errors=[]
  page.on('pageerror',error=>{errors.push(String(error));console.error('PAGE ERROR',String(error))})
  await page.route('**/api/**',async route=>{
    const path=new URL(route.request().url()).pathname
    let body={}
    if(path==='/api/kg/status') body=ready
    else if(path==='/api/kg/neighborhood') {calls.push(route.request().url());body=neighborhood}
    else if(path==='/api/rules/default') body={version:'test',rules:[]}
    else if(path==='/api/agent/messages'||path==='/api/graph/mining') {
      const request=route.request().postDataJSON();calls.push(request.message??request)
      const type=path==='/api/graph/mining'?'mining':request.message.includes('重要性')?'link-analysis':'recommendation'
      const id=`task-${tasks.size}`
      const algorithms=type==='mining'?['louvain','spectral_kmeans']:type==='link-analysis'?['global_pagerank','topic_pagerank']:['item_item_cf','kg_content']
      const result={kg_version:'kg-fixture',projection_version:'proj-fixture',parameters:{user_id:1},movie_titles:{1:'Test Movie'},results:algorithms.map(algorithm=>({algorithm,status:'ready',elapsed_seconds:.01,metrics:type==='mining'?{modularity:.3}:{candidate_count:1},...(type==='mining'?{communities:[{community_id:0,size:1,movies:[1],representatives:[1]}],isolates:[],subgraph:{nodes:[1],edges:[]}}:{ranking:[{movie_id:2,title:'Recommended Movie',score:.125,...(type==='recommendation'?{evidence:[{movie_id:1,rating:5,weight:.25,genres:['Drama']}]}:{})}]} )}))}
      const task={id,task_type:`graph_${type}`,status:'succeeded',result,artifacts:[]};tasks.set(id,task)
      body=path==='/api/graph/mining'?{...task,status:'queued',result:undefined}:{reply:'已创建真实算法调用任务',task_id:id,data:{...task,status:'queued',result:undefined}}
    } else if(['/api/graph/validation','/api/graph/tuning','/api/graph/freeze','/api/graph/test'].includes(path)) {
      const phase=path.split('/').at(-1), id=`task-${tasks.size}`,parameters=route.request().postDataJSON()
      const previous=tasks.get(parameters.source_task_id)
      const result={...previous.result,phase,parameters,selected_config:parameters,evaluation:{split:phase==='test'?'test':'validation',evaluated_users:1,eligible_users:1,k:10},search_log:[],selection_reason:'fixture validation'}
      const task={id,task_type:`graph_${phase}`,status:'succeeded',result,parameters,artifacts:[]};tasks.set(id,task)
      body={...task,status:'queued',result:undefined}
    } else if(path.startsWith('/api/graph/tasks/')) body=tasks.get(path.split('/').at(-1))
    else throw Error(`Unexpected API: ${path}`)
    await route.fulfill({json:body})
  })
  await page.goto(process.env.GRAPH_UI_BASE_URL ?? 'http://127.0.0.1:5174',{waitUntil:'domcontentloaded'}); console.log('Page ready');
  await page.getByText('知识图谱已校验',{exact:true}).waitFor()
  await page.getByRole('button',{name:'浏览图谱',exact:true}).click()
  await page.locator('.kg-node').first().click()
  await page.getByRole('button',{name:'展开关联',exact:true}).click()
  await page.getByRole('button',{name:'定位节点',exact:true}).waitFor({state:'visible'})
  await page.locator('g[aria-label="user:1 RATED movie:1"]').focus(); await page.keyboard.press('Enter')
  await page.getByText('真实评分：5 分',{exact:true}).waitFor()
  await page.getByRole('button',{name:'放大',exact:true}).click(); await page.screenshot({path:'../.pytest-graph-browser.png',fullPage:true})
  await page.getByRole('button',{name:'返回对话 ×',exact:true}).click()
  console.log('Graph interactions passed');
  for(const title of ['电影推荐','电影社区','节点重要性']) {
    await page.locator('.graph-suggestions button').filter({hasText:title}).click()
    if(title==='电影社区') {
      const picker=page.getByRole('dialog',{name:'电影社区分析范围'})
      assert.equal(await picker.locator('select').count(),0)
      await picker.getByRole('button',{name:/全部电影/}).click()
    } else await page.locator('textarea').press('Enter')
    await page.locator('.graph-result').last().getByText('执行完成',{exact:true}).waitFor()
  }
  await page.locator('.graph-result').first().getByText('查看图谱路径与依据（1）',{exact:true}).first().click()
  await page.getByText('用户 1 → 历史电影 Test Movie（5 分） → 类型 Drama → Recommended Movie',{exact:true}).first().waitFor()
  assert.equal(tasks.size,3)
  const quick=page.getByLabel('继续探索',{exact:true})
  await quick.getByRole('button',{name:'电影推荐',exact:true}).click()
  assert.match(await page.locator('textarea').inputValue(),/为用户 1 推荐10部电影/)
  assert.equal(tasks.size,3,'快捷提示只填入草稿，不能自动提交')
  await quick.getByRole('button',{name:'电影社区',exact:true}).click()
  const picker=page.getByRole('dialog',{name:'电影社区分析范围'})
  await picker.getByRole('button',{name:/指定类型/}).click()
  assert.equal(await picker.locator('select').count(),2)
  await page.keyboard.press('Escape')
  assert.equal(tasks.size,3,'仅打开范围选择不能创建任务')
  await quick.getByRole('button',{name:'知识图谱',exact:true}).click()
  assert.equal(await page.locator('textarea').inputValue(),'查看知识图谱')
  assert.equal(await page.locator('textarea').evaluate(element=>element===document.activeElement),true)
  await page.locator('.graph-result').last().getByRole('button',{name:'验证期评价',exact:true}).click()
  await page.locator('.graph-result').last().getByText('执行完成',{exact:true}).waitFor()
  await page.locator('.graph-result').last().getByRole('button',{name:'冻结选定配置',exact:true}).click()
  await page.locator('.graph-result').last().getByText('执行完成',{exact:true}).waitFor()
  await page.locator('.graph-result').last().getByRole('button',{name:'执行最终测试',exact:true}).click()
  await page.locator('.graph-result').last().getByText('执行完成',{exact:true}).waitFor()
  assert.equal(tasks.size,6)
  assert.equal(errors.length,0,errors.join('\n'))
  await page.screenshot({path:'../.pytest-graph-ui-desktop.png',fullPage:true})
  await page.setViewportSize({width:390,height:844})
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true)
  console.log('PASS: graph selection, expansion, rating provenance, three chat tasks, polling, evidence paths, mobile width, persistent quick prompts and context; no runtime errors')
} catch(error) {console.error(error);throw error} finally {await browser.close()}
