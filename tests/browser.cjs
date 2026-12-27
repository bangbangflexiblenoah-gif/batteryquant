// Optional smoke tests. Supply playwright-core via NODE_PATH and a local browser.
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');
const fs = require('node:fs');
(async()=>{
 const channel=process.env.TEST_BROWSER||'chrome';
 const browser=await chromium.launch({channel,headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1360,height:1080},timezoneId:'Asia/Shanghai'});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',req=>{if(/^https?:/.test(req.url()))errors.push(req.url());});
  page.setDefaultTimeout(5000);
  await page.goto(pathToFileURL(path.resolve(__dirname,'../docs/wind-value.html')).href);
  const txt=sel=>page.textContent(sel);
  const click=sel=>page.click(sel);
  const save=async sel=>{
    const [d]=await Promise.all([page.waitForEvent('download'),click(sel)]);
    return fs.readFileSync(await d.path(),'utf8');
  };
  assert.match(await txt('#stats'),/84 \/ 234/);
  assert.equal(await page.inputValue('#date'),'2026-01-01');
  assert.equal(await page.locator('#hours tbody tr').count(),24);
  assert.match(await txt('#hours .highlight'),/75.49/);
  assert.match(await txt('#margin'),/−£0.36/);
  await page.fill('#shift','0');
  assert.match(await txt('#margin'),/£1.44/);
  await page.fill('#fee','4');
  assert.match(await txt('#feeResult'),/−£168.86/);
  await click('[data-filter=accuracy_only]');
  await page.locator('#plot').press('ArrowRight');
  assert.match(await txt('#story'),/更准但少赚/);
  assert.equal(await page.locator('#case').isVisible(),false);
  const data=await save('#export');
  assert.equal(data.trim().split('\r\n').length,356);
  assert.equal(data.match(/,accuracy_only,/g).length,84);
  await page.fill('#note','My own experiment');
  assert.match(await save('#exportNote'),/My own experiment/);
  await page.fill('#date','2026-03-29');
  assert.equal(await page.inputValue('#date'),'2026-03-29');
  await click('#lang');
  assert.match(await txt('h1'),/forecasting/);
  for(const period of ['dev_2025','test_2026']){
    await page.selectOption('#period',period);
    for(const model of ['ridge','lgbm']){
      await page.selectOption('#model',model);
      for(const option of await page.locator('#battery option').all()){
        await page.selectOption('#battery',await option.getAttribute('value'));
        const n=period==='dev_2025'?365:355;
        assert.equal(await page.locator('svg#svg circle').count(),n+1);
        assert.ok(await page.evaluate(()=>types.every((k,i)=>points.filter(p=>p.q===i).length===panel.stats[k])));
        assert.doesNotMatch(await page.locator('#svg').innerHTML(),/NaN|Infinity/);
      }
    }
  }
  for(const width of [320,360,390,768,960,1060,1366]){
    await page.setViewportSize({width,height:870});
    for(let i=0;i<2;i++){
      await click('#lang');
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth),0,'overflow at '+width);
    }
  }
  assert.deepEqual(errors,[]);
  console.log(channel,'PASS 28 scenarios, 7 widths, EN/ZH, CSV, notes, ledger, fee and hand calculation');
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
