(() => {
 'use strict';
 const $ = s => document.querySelector(s);
 const all = s => Array.from(document.querySelectorAll(s));
 const {scenes, results, methods, cases} = window.CM_DATA, links = window.CM_LINKS || {}, icon = window.cmIcon;
 const clamp = (x,min,max) => Math.max(min,Math.min(max,x));
 const image = n => 'assets/figures/Fig'+String(n).padStart(2,'0')+'.png';
 const label = ['No target change','Hard surfaces','Bare ground','Low vegetation','Gain','Ignored'];
 const color = ['183438','ed7363','f0b459','7bcf8a','52bdd9','d6cde8'];
 all('[data-legend]').forEach(el=>{
   el.innerHTML=label.map((s,i)=>el.dataset.legend==='map'&&(!i||i===5)?'':`<span><i style="background:#${color[i]}"></i>${s}</span>`).join('');
 });
 function pressed(q,active){all(q+' button').forEach((b,i)=>b.setAttribute('aria-pressed',i===active))}
 const stage=$('#stage'), view=$('#viewport'), handle=$('#divider'), module=$('#scene-module');
 const fmt = date => new Intl.DateTimeFormat('en-US',{month:'short',year:'numeric',timeZone:'UTC'}).format(new Date(date));
 let scene=0, mode='pair', split=50, zoom=1, cx=.5, cy=.5, side=1, pan=null, fitted=false;
 function compare(value){
   split=clamp(value,0,100);
   stage.style.setProperty('--split',split+'%');
   handle.setAttribute('aria-valuenow',Math.round(split));
 }
 function render(){
   const w=stage.clientWidth, h=stage.clientHeight;
   if(!w||!h)return;
   const minimum=Math.min(w,h)/Math.max(w,h);
   if(fitted||zoom<=minimum){zoom=minimum;fitted=true}
   side=Math.round(Math.max(w,h)*zoom);
   const left=Math.round(side<w?(w-side)/2:clamp(w/2-cx*side,w-side,0)),top=Math.round(side<h?(h-side)/2:clamp(h/2-cy*side,h-side,0));
   cx=(w/2-left)/side;cy=(h/2-top)/side;
   all('.world').forEach(el=>Object.assign(el.style,{width:side+'px',height:side+'px',transform:`translate3d(${left}px,${top}px,0)`}));
   const mpp=4096*.6/side;
   const length=[500,250,200,100,50,25,20,10].find(x=>x/mpp<=Math.min(w*.25,133))||10;
   $('#scale-bar').textContent=length+' m';
   $('#scale-bar').style.width=length/mpp+'px';
   $('#zoom-in').disabled=zoom>=7;$('#zoom-out').disabled=zoom<=minimum;
 }
 function reset(){
   fitted=false;
   [cx,cy,zoom]=[[.61,.605,1.36],[.5,.52,1],[.5,.55,1.1]][scene];
   compare(50);render();
 }
 function changeScale(factor){fitted=false;zoom=Math.min(zoom*factor,7);render()}
 function hideHint(){$('.stage-tip').hidden=true}
 function opacity(){
   const v=$('#opacity').value;
   all('.thematic').forEach(el=>el.style.opacity=v/100);
   $('.overlay-opts output').value=v+'%';
 }
 function drawScene(){
   const {site,state,theme,t1,t2}=scenes[scene], path='assets/scenes/'+site+'-';
   const pair=mode==='pair', both=mode==='both';
   const oldDate=fmt(t1),newDate=fmt(t2);
   function src(q,f,alt){
     const el=$(q);
     if(el.getAttribute('src')!==path+f)el.src=path+f;
     el.alt=alt;
   }
   src('#t1',pair?'T1.jpg':'T2.jpg',state+' in '+(pair?oldDate:newDate));
   src('#t2','T2.jpg',state+' in '+newDate);
   if(!pair)src('#right-mask',mode==='ref'?'ref.png':'pred.png',mode==='ref'?'Reference labels':'Predicted changes');
   if(both)src('#left-mask','ref.png','Reference labels');
   $('#left-mask').hidden=!both;$('#right-mask').hidden=pair;
   $('#split-side').hidden=handle.hidden=!(pair||both);
   handle.setAttribute('aria-label',pair?'Before and after divider':'Reference and prediction divider');
   $('#stamp1').innerHTML=pair?`Before <span>${oldDate}</span>`:(mode==='pred'?'CanopyMatch':'Reference');
   $('#stamp2').innerHTML=pair?`After <span>${newDate}</span>`:(both?'CanopyMatch':newDate);
   $('#location').textContent=state+', USA';
   $('#site-number').textContent=site; $('#site-type').textContent=theme;
   $('#site-link').href='dataset/index.html?site='+site;
   $('.overlay-opts').hidden=pair;
   pressed('#modes',['pair','ref','pred','both'].indexOf(mode));
   opacity();render();
 }
 function move(delta){hideHint();scene=(scene+delta+scenes.length)%scenes.length;reset();drawScene()}
 $('#prev').onclick=()=>move(-1);
 $('#next').onclick=()=>move(1);
 $('#opacity').oninput=opacity;
 all('#modes button').forEach(b=>b.onclick=()=>{
   mode=b.dataset.mode;hideHint();if(split<5||split>95)compare(50);drawScene()
 });
 $('#zoom-in').onclick=()=>changeScale(1.32);
 $('#zoom-out').onclick=()=>changeScale(1/1.32);
 $('#reset').onclick=reset;
 $('#fit').onclick=()=>{hideHint();fitted=true;cx=cy=.5;compare(50);render()};
 view.ondblclick=e=>{
   const r=stage.getBoundingClientRect();
   cx+=(e.clientX-r.left-r.width/2)/side;cy+=(e.clientY-r.top-r.height/2)/side;
   changeScale(1.6)
 };
 function expand(){
   const big=module.classList.toggle('big');
   const b=$('#expand');
   b.title=big?'Exit expanded view':'Expand view';b.setAttribute('aria-label',b.title);
   b.innerHTML=icon(big?'close':'expand');
   all('main>section:not(.scene), #site-header, footer, .map-caption').forEach(el=>el.inert=big);
   hideHint();render();b.focus({preventScroll:true});
 }
 $('#expand').onclick=expand;
 document.addEventListener('keydown',e=>{if(e.key==='Escape'&&module.classList.contains('big'))expand()});
 handle.onpointerdown=e=>{if(e.button!==0)return;e.preventDefault();hideHint();handle.setPointerCapture(e.pointerId)};
 handle.onpointermove=e=>{
   if(!handle.hasPointerCapture(e.pointerId))return;
   compare((e.clientX-stage.getBoundingClientRect().left)/stage.clientWidth*100);
 };
 handle.onkeydown=e=>{
   const dest={ArrowLeft:split-2,ArrowRight:split+2,Home:0,End:100};
   if(e.key in dest){e.preventDefault();hideHint();compare(dest[e.key])}
 };
 view.onpointerdown=e=>{
   if(e.button!==0||pan)return;
   pan={x:e.clientX,y:e.clientY,cx,cy,id:e.pointerId};view.setPointerCapture(e.pointerId);hideHint();
 };
 view.onpointermove=e=>{
   if(!pan||e.pointerId!==pan.id)return;
   cx=pan.cx-(e.clientX-pan.x)/side;cy=pan.cy-(e.clientY-pan.y)/side;render();
 };
 view.onlostpointercapture=view.onpointerup=view.onpointercancel=()=>pan=null;
 view.addEventListener('wheel',e=>{
   if(!module.classList.contains('big')||e.ctrlKey)return;
   e.preventDefault();
   const box=stage.getBoundingClientRect(), dx=e.clientX-box.left-box.width/2,dy=e.clientY-box.top-box.height/2;
   const old=side,oldx=cx,oldy=cy;
   changeScale(Math.exp(-clamp(e.deltaY,-140,140)*.002));
   cx=oldx+dx*(1/old-1/side);cy=oldy+dy*(1/old-1/side);render()
 },{passive:false});
 reset();drawScene();new ResizeObserver(render).observe(stage);

 const titles=['','Ambiguities in tree cover change detection','FineTree-CD construction and geographic splits','Dataset characteristics','CanopyMatch network architecture','Structure–appearance decomposition','Competitive matching and reliability mixing','FineTree-CD comparisons','SECOND and LsSCD-Ex comparisons','Object recall and false alarms','Continuous scene mapping','Component ablations'];
 $('#sample-row').innerHTML=[0,1,2,4].map((k,i)=>{
   const id=cases[k].id, root=`assets/comparisons/${id}/`, name=['Loss to hard surfaces','Loss to bare ground','Loss to low vegetation','Tree cover gain'][i];
   return `<a href="dataset/index.html?id=${id}"><span class="photo"><img loading="lazy" alt="${name}" src="${root}T2.jpg"><img loading="lazy" alt="" src="assets/explorer/${id.slice(0,4)}/${id}/semantic_overlay.png"><img loading="lazy" alt="" src="${root}T1.jpg"></span><span class="sample-name">${name}${icon('arrow',15)}</span><small>${['Alabama','Oregon','Alabama','Arkansas'][i]} · ${id}</small></a>`;
 }).join('');
 function showMethod(n){
   pressed('#method-nav',n-4);
   const img=$('#method-figure');
   img.src=image(n);img.alt=titles[n];$('#method-zoom').dataset.enlarge=n;
   $('#method-caption').textContent=`Fig. ${n}   ·   ${titles[n]}`;
 }
 all('[data-fig]').forEach(b=>b.onclick=()=>showMethod(+b.dataset.fig));
 showMethod(4);
 const light=$('#lightbox');
 all('[data-enlarge]').forEach(b=>b.onclick=()=>{
   const n=Number(b.dataset.enlarge), img=$('.scroll-figure img');
   $('#image-name').textContent=`Fig. ${n}  ·  ${titles[n]}`;
   $('#fig-download').href=image(n);img.src=image(n);img.alt=titles[n];
   img.classList.remove('actual');light.showModal();$('.scroll-figure').scrollTo(0,0)
 });
 $('.scroll-figure img').onclick=e=>{
   const img=e.target, box=img.getBoundingClientRect(), zoom=img.classList.toggle('actual'), pane=img.parentElement;
   const x=(e.clientX-box.left)/box.width,y=(e.clientY-box.top)/box.height;
   pane.scrollTo(zoom?x*img.width-pane.clientWidth/2:0,zoom?y*img.height-pane.clientHeight/2:0);
 };
 all('dialog').forEach(d=>{
   d.querySelector('.close').onclick=()=>d.close();
   d.addEventListener('click',e=>{if(e.target===d)d.close()});
 });

 let bench=0, col=8, dir=-1;
 const dataNames=['finetree','second','lsscd_ex'];
 function scores(){
   const names=bench?['Method','Loss IoU','Gain IoU','mF1','mIoU']:['Method','Params (M)','Hard IoU','Bare IoU','Low veg. IoU','Gain IoU','Loss IoU','mF1','mIoU'];
   const rows=results[bench].slice().sort((a,b)=>dir*(col?(a[col]-b[col]):a[0].localeCompare(b[0])));
   const winners=names.map((_,i)=>i===0?null:(i===1&&!bench?Math.min:Math.max)(...rows.map(r=>r[i])));
   const th=names.map((name,i)=>`<th scope="col" aria-sort="${i!==col?'none':dir===1?'ascending':'descending'}"><button>${name}${col===i?(dir===1?' ↑':' ↓'):icon('sort',12)}</button></th>`).join('');
   const tr=rows.map(row=>`<tr class="${row[0]==='CanopyMatch'?'ours':''}">${row.map((v,i)=>`<td class="${winners[i]===v?'top':''}">${i?v.toFixed(2):v+(v==='BT-SCD'&&bench===2?'†':'')}</td>`).join('')}</tr>`).join('');
   $('#scores').innerHTML=`<thead><tr>${th}</tr></thead><tbody>${tr}</tbody>`;
   all('#scores button').forEach((b,i)=>b.onclick=()=>{
     dir=i===col?-dir:(i===0||(i===1&&!bench)?1:-1);col=i;scores();all('#scores button')[i].focus({preventScroll:true})
   });
   $('#eval-note').textContent='Test scores in %. Foreground means exclude the background. '+(bench===0?'Loss IoU merges all three post-loss classes.':bench===2?'† BT-SCD uses class weighting on LsSCD-Ex.':'Loss and gain are evaluated separately.');
   $('#download-scores').href=`assets/downloads/scores_${dataNames[bench]}.csv`;
   pressed('#bench',bench)
 }
 all('#bench button').forEach((b,i)=>b.onclick=()=>{bench=i;col=results[i][0].length-1;dir=-1;scores()});
 scores();
 const select=$('#case'), baseline=$('#baseline'), roi=$('#roi');
 cases.forEach((c,i)=>select.add(new Option(c.title,i)));
 methods.slice(0,-1).forEach((m,i)=>baseline.add(new Option(results[0][i][0],m)));
 baseline.value='msc_rgb';
 let detail=false;
 function showCase(){
   const entry=cases[+select.value], id=entry.id, [x,y,w,h]=entry.roi, root=`assets/comparisons/${id}/`;
   const size=Math.min(512,Math.max(w,h)*1.25), dx=clamp(x+(w-size)/2,0,512-size),dy=clamp(y+(h-size)/2,0,512-size);
   roi.disabled=size===512;
   if(roi.disabled)detail=false;
   roi.querySelector('span').textContent=detail?'Show full patch':'Zoom to detail';roi.setAttribute('aria-pressed',detail);
   const files=['T1.jpg','T2.jpg','ref.png',baseline.value+'.png',methods.at(-1)+'.png'];
   const caps=[fmt(entry.t1),fmt(entry.t2),'Reference',baseline.selectedOptions[0].textContent,'CanopyMatch'];
   $('#examples-view').innerHTML=files.map((file,i)=>{
     const style=detail?`transform-origin:0 0;transform:scale(${512/size}) translate(${-dx/5.12}%,${-dy/5.12}%)`:'';
     const box=detail||roi.disabled?'':`<i style="left:${x/5.12}%;top:${y/5.12}%;width:${w/5.12}%;height:${h/5.12}%"></i>`;
     return `<figure><div><img alt="${caps[i]} · ${id}" src="${root+file}" style="${style}">${box}</div><figcaption>${caps[i]}</figcaption></figure>`;
   }).join('');
   $('#case-note').textContent=id+'  ·  '+[
     'The new development contains both hard surfaces and bare soil.',
     'Bare ground and low vegetation occur side by side in this clearing.',
     'Low vegetation replaces part of the tree canopy while the area remains green.',
     'CanopyMatch misses part of the lower edge of this clearing.',
     'New canopy follows the edge of the track.',
     'The reference contains no target change. CanopyMatch predicts extensive loss to low vegetation.'
   ][+select.value];
   $('#case-link').href='dataset/index.html?id='+id;
 }
 select.onchange=()=>{detail=false;showCase()};baseline.onchange=showCase;roi.onclick=()=>{detail=!detail;showCase()};showCase();

 const bib="@unpublished{jia_canopymatch,\n  author = {Jia, Xiangyu and Chen, Zhibo and Zhang, Xinpeng and Mu, Liping and Xue, Xiaojing and Zhao, Yongjun and Ji, Shaoxiang and Zhang, Shengyi and Liu, Chenyang},\n  title = {{CanopyMatch}: Local Competitive Matching for Fine-Grained Tree Cover Change Detection in High-Resolution Imagery},\n  note = {Research manuscript, Beijing Forestry University}\n}", abstract=["In aerial imagery, a clearing can remain green as grasses replace trees, while a change in viewing angle can make intact crowns appear to shift. Local alignment can compensate for these shifts but may conceal canopy loss if several locations match the same surviving crown. We introduce FineTree-CD, a benchmark of 4,000 pairs of 0.6 m aerial images from 214 sites across 24 U.S. states. Its five classes distinguish no target change, tree cover gain and loss to hard surfaces, bare ground or low vegetation. We propose CanopyMatch, which separates structural and appearance cues and uses partial optimal transport to match canopy structures across dates. Each candidate has a limited capacity shared by competing matches. CanopyMatch estimates match reliability from the transport plan and gives greater weight to structural differences at the original locations where matches are ambiguous. Date-specific semantic predictions identify the direction of change and post-loss cover.", "We trained CanopyMatch separately on three datasets. Mean intersection over union (IoU) across foreground classes reached 80.29% on FineTree-CD, 26.15% on SECOND and 20.80% on LsSCD-Ex. On FineTree-CD test patches, CanopyMatch detected 70.33% of loss objects in the 25–100 m² range under one-to-one matching. Its IoU exceeded that of MSCNet-RGB by 0.14 percentage points for all loss classes combined and by 5.76 points for loss to hard surfaces. Evaluating post-loss cover reveals differences in mapping accuracy that a single loss score can obscure."];
 $('#citation-code').textContent=bib;
 async function copy(btn){
   try{
     try{await navigator.clipboard.writeText(bib)}
     catch{
       const pad=document.createElement('textarea');
       pad.value=bib;pad.style.cssText='position:fixed;opacity:0;top:0';
       (btn.closest('dialog')||document.body).appendChild(pad);pad.select();
       const ok=document.execCommand('copy');pad.remove();btn.focus({preventScroll:true});
       if(!ok)throw Error();
     }
     btn.innerHTML=icon('check')+' Copied';
   }catch{
     const node=btn.closest('dialog')?.querySelector('pre')||$('#citation-code');
     const range=document.createRange();range.selectNodeContents(node);
     const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
     btn.textContent='Use ⌘C or Ctrl+C';
   }
   setTimeout(()=>{btn.innerHTML=icon('copy')+'Copy BibTeX'},2300)
 }
 const file=(url,name,featured=false,download=true)=>url?`<a href="${url}" class="${featured?'action primary':'text-link'}" ${download?'download':'target="_blank" rel="noopener"'}>${name} ${icon(download?'download':'arrow',16)}</a>`:'';
 const pkg='assets/downloads/';
 const allFiles=items=>'<div class="resource-line compact">'+items.map(([f,t])=>file(pkg+f,t)).join('')+'</div>';
 const dialog=$('#details');
 function details(which){
   let t,html;
   switch(which){
    case 'paper':
      t='Abstract';
      html=abstract.map(p=>`<p>${p}</p>`).join('')+
        `<div class="resource-line">${file(links.paper,'Manuscript PDF',true,false)}${file(pkg+'canopymatch.bib','BibTeX')}</div>`;
      break;
    case 'code':
      t='CanopyMatch source code';
      html=`<p>The source archive includes training, inference and evaluation scripts, dataset configurations and instructions for setting up the backbone. Model weights and training data are separate.</p>
        <div class="resource-line">${file(pkg+'CanopyMatch.zip','Download code',true)}${file(links.readme,'Read the README',false,false)}</div>
        <p>Training configurations</p>`+allFiles([['finetree.yaml','FineTree-CD'],['second.yaml','SECOND'],['lsscd_ex.yaml','LsSCD-Ex']]);
      break;
    case 'data':
      t='FineTree-CD';
      html=`<p>Explore 4,000 image pairs and their labels. The archive contains 512 × 512 RGB and near-infrared imagery, pixel labels, metadata and site-disjoint training, validation and test splits.</p>
        <div class="resource-line"><a class="action primary" href="dataset/index.html">Open explorer ${icon('arrow')}</a>${links.data?.startsWith('https://') ? file(links.data,'View on Zenodo · 6.12 GB',false,false) : file(links.data,'Dataset ZIP · 6.12 GB')}</div>
        <p>Metadata and sample lists</p>`+allFiles([['manifest.csv','Manifest'],['sites.csv','Sites'],['statistics.json','Statistics']])+allFiles([['train.txt','Training · 2,800'],['val.txt','Validation · 600'],['test.txt','Test · 600']]);
      break;
    case 'cite':
      t='Citation';
      html=`<pre>${bib}</pre><div class="resource-line"><button class="action primary copy">${icon('copy')}Copy BibTeX</button>${file(pkg+'canopymatch.bib','Download .bib')}</div>`;
   }
   $('#dialog-body').innerHTML=`<h2 id="resource-title">${t}</h2>${html}`;
   dialog.showModal();dialog.scrollTop=0;
 }
 document.addEventListener('click',e=>{
   const b=e.target.closest('[data-dialog],.copy');
   if(b?.dataset.dialog)details(b.dataset.dialog);
   else if(b)copy(b)
 });
})();
