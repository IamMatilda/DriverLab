'use strict';
const $=id=>document.getElementById(id);
const fmt=(x,n=2)=>x==null?'—':Number(x).toFixed(n).replace('.',',');
const stamp=t=>fmt(t,3)+' с';
const deg=x=>x==null?'—':fmt(x,1)+'°';
const zones={forward:'Вперёд',down:'Вниз',side:'В сторону',left:'Влево',right:'Вправо',panel:'На приборы',mirror:'В зеркало'};
const labels={A:'А · Голова',B:'Б · Взгляд',mouth:'Раскрытие рта',eyes:'Закрытие глаз'};
const stops={return:'Возврат',gap:'Пропуск',end:'Конец записи'};
const reasons={eyes:'Не видны глаза',pose:'Неясная поза',multiple:'Несколько лиц',face:'Нет лица',scene:'Нет изображения',small:'Лицо мелкое'};
let rows=[],events=[],mode='',pos=0,controller,ws,stream,player,objectURL,working=false,meta={},options={},refs={},prevImage=null;
const movie=$('movie'),still=$('still'),timeline=$('timeline'),boxes=$('boxes');
const instructions={forward:'Смотрите вперёд',down:'Смотрите вниз',left:'Посмотрите влево',right:'Посмотрите вправо',panel:'Посмотрите на приборы',mirror:'Посмотрите в салонное зеркало'};
let sound,played=new Set();
$('sound').onclick=async()=>{
 const b=$('sound'),on=b.getAttribute('aria-pressed')!=='true';
 if(on){
  try{sound??=new AudioContext();await sound.resume()}catch{return notice('Браузер заблокировал звук.')}
 }
 b.setAttribute('aria-pressed',String(on));b.textContent=on?'Звук включён':'Звук выключен';
};
function warnOnce(alerts){
 if(mode!=='camera'||!stream)return;
 let fresh=false;
 for(const a of alerts){
  const key=a.kind+'/'+a.start;
  if(!played.has(key)){fresh=true;played.add(key)}
 }
 if(!fresh||$('sound').getAttribute('aria-pressed')!=='true'||sound?.state!=='running')return;
 const osc=sound.createOscillator(),gain=sound.createGain(),t=sound.currentTime;
 osc.frequency.value=740;gain.gain.setValueAtTime(0,t);
 gain.gain.linearRampToValueAtTime(.12,t+.02);gain.gain.linearRampToValueAtTime(0,t+.25);
 osc.connect(gain).connect(sound.destination);osc.start(t);osc.stop(t+.26);
}
$('focus').onclick=()=>{
 const on=document.body.classList.toggle('focus');
 $('focus').setAttribute('aria-pressed',String(on));$('focus').textContent=on?'Все показатели':'Режим водителя';
 overlay(rows[pos]);if(!on)chart();
};
const key='driverlab.sessions.v1';
function historyList(){
 try{const a=JSON.parse(localStorage.getItem(key));if(Array.isArray(a))return a}catch{}
 return [];
}
function archive(){
 if(mode==='demo'||!rows.length)return;
 const valid=rows.filter(r=>!r.cal);
 if(!valid.length)return;
 const known=valid.filter(r=>r.b!=null&&r.b!=='side');
 const n=known.filter(r=>['down','panel'].includes(r.b)).length;
 const summary={at:Date.now(),mode,eye_mode:options.eye_mode,enhanced:options.enhanced,seconds:valid.at(-1).t-valid[0].t,
   frames:valid.length,known:known.length,down:n,phone:valid.filter(r=>r.phone).length,
   alerts:events.filter(e=>e.kind!=='A'&&e.alert!=null).length};
 try{localStorage.setItem(key,JSON.stringify([summary,...historyList()].slice(0,20)))}catch{notice('Не удалось сохранить сводку в браузере.')}
}
function drawHistory(){
 const list=historyList(),box=$('summaries');
 box.textContent=list.length?'':'Завершённых сеансов пока нет.';
 $('clearHistory').disabled=!list.length;
 for(const r of list){
  const el=document.createElement('article');
  el.textContent=new Date(r.at).toLocaleString('ru-RU')+' · '+(r.mode==='camera'?'Камера':'Файл')+' · '+fmt(r.seconds,1)+' с · '+eyeNames[r.eye_mode||'legacy'];
  const sub=document.createElement('small'),bar=document.createElement('div'),fill=document.createElement('div');
  const percent=r.known?100*r.down/r.known:0;
  sub.textContent=(r.enhanced?'С фильтрами':'Базовый режим')+' · Предупреждений '+r.alerts+' · Телефон в '+r.phone+' из '+r.frames+' кадров · Вниз '+(r.known?fmt(percent,1)+'% ('+r.down+' из '+r.known+')':'нет оценки');
  bar.className='meter';fill.style.width=percent+'%';bar.append(fill);el.append(sub,bar);box.append(el)
 }
}
$('history').onclick=()=>{drawHistory();$('records').showModal()};
$('clearHistory').onclick=()=>{if(confirm('Удалить все сводки в этом браузере?')){localStorage.removeItem(key);drawHistory()}};
const profileKey='driverlab.calibration.v1';
let device='',finishedAt;
const eyeChart=$('eye-chart');
const eyeChartKinds={
 eyes:{lane:0,label:'Глаза',warning:'Длительное закрытие глаз'},
 mouth:{lane:1,label:'Зевок',warning:'Возможный зевок'},
 B:{lane:2,label:'Взгляд',warning:'Отвод взгляда'}
};
let eyeChartView,eyeChartRequest;
function profiles(){
 try{
  const list=JSON.parse(localStorage.getItem(profileKey));
  if(Array.isArray(list))return list.filter(r=>r&&typeof r.name==='string'&&r.refs?.forward);
 }catch{}
 return [];
}
function fillProfiles(){
 const choices=profiles().filter(r=>r.device===$('devices').value&&r.roi===saved.roi);
 $('profiles').replaceChildren(new Option('Пройти заново',''),...choices.map(r=>new Option(r.name+' · '+Object.keys(r.refs).length+' поз.',r.id)));
 $('forget').hidden=true;
}
$('profiles').onchange=()=>{
 $('forget').hidden=!$('profiles').value;
 $('hint').textContent=$('profiles').value?'Используйте профиль того же человека при прежнем положении камеры и сиденья.':'Смотрите вперёд и следуйте подсказкам.';
};
$('forget').onclick=()=>{
 if(!confirm('Удалить выбранный профиль из браузера?'))return;
 try{
  localStorage.setItem(profileKey,JSON.stringify(profiles().filter(p=>p.id!==$('profiles').value)));
  fillProfiles();$('profiles').onchange()
 }catch{notice('Не удалось удалить профиль.')}
};
$('remember').onclick=()=>{
 if(!device||!refs.forward)return;
 const name=prompt('Имя профиля. В браузере сохранятся опорные измерения без фото и видео.')?.trim().slice(0,40);
 if(!name)return;
 const list=profiles(),same=p=>p.name===name&&p.device===device&&p.roi===options.roi;
 if(list.some(same)&&!confirm('Заменить одноимённый профиль этой камеры?'))return;
 try{
  const record={id:crypto.randomUUID(),device,roi:options.roi,name,refs};
  localStorage.setItem(profileKey,JSON.stringify([record,...list.filter(p=>!same(p))]));
  $('remember').textContent='Профиль сохранён'
 }catch{notice('Не удалось сохранить профиль в браузере.')}
};
$('report').onclick=()=>{
 const root=$('printout');root.replaceChildren();
 function add(tag,txt){const el=document.createElement(tag);el.textContent=txt;root.append(el);return el}
 const observations=rows.filter(r=>!r.cal);
 if(!observations.length)return;
 const known=observations.filter(r=>r.b!=null&&r.b!=='side');
 const down=known.filter(r=>['down','panel'].includes(r.b));
 const eventsB=events.filter(e=>e.kind==='B');
 add('h2','DriverLab · Отчёт по сеансу');
 add('p',finishedAt.toLocaleString('ru-RU')+' · '+({camera:'Камера',file:'Видеофайл',demo:'Демонстрация'})[mode]);
 add('p',stamp(observations.at(-1).t-observations[0].t)+' без калибровки · '+observations.length+' кадров · YOLO11'+observations[0].model+' · '+observations[0].provider);
 add('p',(options.enhanced?'С фильтрами':'Базовый режим')+' · Порог отвода '+fmt(options.limit,1)+' с · Уверенность от '+fmt(options.confidence)+' · Опорных поз '+Object.keys(refs).length);
 if(meta.calibrationNote)add('p',meta.calibrationNote);
 add('p','Состояние глаз · '+eyeNames[options.eye_mode]);
 if(options.eye_mode!=='legacy'){
  const methods=['ear','cnn','hybrid'];
  if(options.eye_mode==='context')methods.push('context');
  for(const k of methods){
   const valid=observations.filter(r=>r.eye_states?.[k]!=null);
   add('p',eyeNames[k]+' — закрыты на '+valid.filter(r=>r.eye_states[k]).length+
    ' кадрах, открыты на '+valid.filter(r=>!r.eye_states[k]).length+
    ', без оценки '+(observations.length-valid.length)+'.');
  }
  if(options.eye_mode==='context'){
   const disputed=observations.filter(r=>r.eye_states?.ear===true&&r.eye_states.context===null);
   add('p','Спорные закрытия при взгляде или наклоне вниз · '+disputed.length+' кадров без оценки.');
  }
  add('small','График и предупреждения относятся к выбранному методу. В CSV его результат записан в столбце «глаза_закрыты». Пустое поле означает, что оценки нет.');
 }
 add('h3','Доступность измерений');
 const chart=(title,n,total)=>{
  add('p',title+' · '+n+' из '+total+(total?' ('+fmt(n*100/total,1)+'%)':' · нет оценки'));
  const bar=add('div',''),fill=document.createElement('div');bar.className='meter';
  fill.style.width=(total?n*100/total:0)+'%';bar.append(fill)
 };
 chart('Определено направление',known.length,observations.length);
 chart('Вниз среди кадров с оценкой',down.length,known.length);
 chart('Обнаружен телефон',observations.filter(r=>r.phone).length,observations.length);
 add('h3','Предупреждения');
 for(const k of ['A','B','eyes','mouth']){
  const signals=events.filter(e=>e.kind===k&&e.alert!=null);
  add('p',labels[k]+' — '+signals.length);
 }
 add('p','Возможная связь с телефоном у '+eventsB.filter(e=>e.alert!=null&&e.target==='phone').length+' предупреждений Б.');
 add('p','Самый длительный отвод по Б — '+(eventsB.length?stamp(eventsB.reduce((v,e)=>Math.max(v,e.observed),0)):known.length?'не обнаружен':'нет оценки')+'.');
 add('small','Показатели А и Б относятся к одной записи. Их нельзя складывать. Отсутствие оценки не означает взгляд вперёд. Результаты исследовательского прототипа требуют проверки по видео.');
 $('reportdlg').showModal()
};
$('print').onclick=()=>window.print();
const eyeNames={legacy:'Исходный EAR',ear:'Уточнённый EAR',cnn:'Нейросеть',hybrid:'EAR и нейросеть',context:'EAR с учётом взгляда'};
$('eyeMode').onchange=()=>{$('contextHint').hidden=$('eyeMode').value!=='context'};
function eyeText(v){return v==null?'Нет оценки':v?'Закрыты':'Открыты'}
async function listModels(){
 try{
  const response=await fetch('/detectors');
  if(!response.ok)return;
  const {models,default:preferred,eyes,context}=await response.json();
  const extra=$('eyeMode').querySelector('[value="context"]');
  if(!context)extra?.remove();
  else if(extra)extra.disabled=!eyes;
  if(eyes&&!$('settings').open&&(!mode||mode==='demo')){
   $('eyeMode').value=saved.eye_mode='ear';
  }else if(!eyes){
   for(const option of $('eyeMode').options)option.disabled=option.value!=='legacy';
   $('eyeHint').textContent='Для дополнительных режимов запустите setup.cmd и перезапустите приложение.';
  }
  const select=$('model');
  for(const name of models)if(name!=='n')select.add(new Option('YOLO11'+name,name));
  if(!mode&&!$('settings').open){select.value=preferred;saved.model=preferred}
  $('modelHint').textContent='Рекомендуется YOLO11'+preferred+'. '+(models.length===1?'Для добавления моделей запустите models.cmd. ':'')+'Примеры используют сохранённые результаты YOLO11n.';
 }catch{}
}
function settings(){
 return {eye_mode:$('eyeMode').value,model:$('model').value,extended:$('extended').checked,enhanced:$('enhanced').checked,confidence:+$('confidence').value,limit:+$('limit').value,bridge:+$('bridge').value,roi:$('roi').value,holder:$('holder').value,down:$('down').value==='yes'};
}
let saved=settings();
function notice(text=''){$('notice').textContent=text;$('notice').hidden=!text}
function state(busy,text){
 working=busy;$('status').textContent=text;
 for(const id of ['choose','examples','camera','prefs'])$(id).disabled=busy;
 $('stop').hidden=!busy;
 for(const id of ['seek','prev','next','play'])$(id).disabled=busy||mode==='camera';
}
function closeVideo(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('check').srcObject=null;movie.srcObject=null}
function pause(){clearTimeout(player);player=0;$('play').textContent='▶'}
function reset(kind,title){
 $('welcome').hidden=true;$('results').hidden=false;
 pause();closeVideo();notice();rows=[];events=[];meta={};refs={};pos=0;prevImage=null;
 options={...saved};mode=kind;finishedAt=null;played.clear();$('report').hidden=true;$('remember').hidden=true;$('remember').textContent='Сохранить профиль';
 if(mode==='demo'){options.model='n';options.eye_mode='legacy'}
 $('sound').hidden=kind!=='camera';$('brief').textContent='Подготовка…';
 $('method').textContent=options.enhanced?'Сглаживание и проверка телефона':'Базовый режим';
 state(true,'Подготовка…');
 if(objectURL)URL.revokeObjectURL(objectURL);
 objectURL=null;movie.removeAttribute('src');movie.load();movie.hidden=true;still.hidden=true;
 $('tag').textContent=({camera:'КАМЕРА',file:'ФАЙЛ',demo:'ДЕМО'})[mode];
 $('name').textContent=title;$('subtitle').textContent=title;
 $('calibration').textContent='';$('gauges').replaceChildren();$('flag').hidden=true;
 $('frame').textContent='';$('clock').textContent='';$('elapsed').textContent='';$('target').textContent='';$('speed').textContent='';$('fill').style.width='0';
 $('seek').value=0;$('seek').max=0;surface(boxes);surface(timeline);surface(eyeChart);eyeChartView=null;$('eye-chart-value').textContent='—';hideEyeChartHint();renderLog();
}
function surface(canvas){
 const dpr=window.devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
 canvas.width=w*dpr;canvas.height=h*dpr;
 let ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);return {ctx,w,h};
}
function overlay(r){
 const {ctx,w,h}=surface(boxes);
 const src=movie.hidden?still:movie;
 const iw=src.videoWidth||src.naturalWidth,ih=src.videoHeight||src.naturalHeight;
 if(!iw||!ih||!r)return;
 const scale=Math.min(w/iw,h/ih),W=iw*scale,H=ih*scale,L=(w-W)/2,T=(h-H)/2;
 function box(rect,color,text){
  let [x,y,a,b]=rect;x=L+x*W;y=T+y*H;
  ctx.strokeStyle='#161618aa';ctx.lineWidth=4;ctx.strokeRect(x,y,L+a*W-x,T+b*H-y);
  ctx.strokeStyle=color;ctx.lineWidth=2;ctx.strokeRect(x,y,L+a*W-x,T+b*H-y);
  if(!text)return;
  ctx.font='600 12px Segoe UI';let width=ctx.measureText(text).width+14;
  let ty=y>23?y-21:y;ctx.fillStyle=color;ctx.fillRect(x-1,ty,width,21);
  ctx.fillStyle='#202124';ctx.fillText(text,x+6,ty+15);
 }
 if(mode!=='demo'&&options.roi){ctx.setLineDash([5,4]);box(options.roi.split(',').map(Number),'#bcbcc2');ctx.setLineDash([])}
 if(r.face)box(r.face,'#f3f3f4',zones[r.b]||'Лицо');
 for(const p of r.confirmed||[])box(p.box,p.area==='driver'?'#ffcd70':'#c5c6cb','Телефон '+Math.round(p.score*100)+'%');
}
function chart(){
 const {ctx,w,h}=surface(timeline);if(!rows.length)return;
 if(document.body.classList.contains('focus'))return;
 let first=0;
 if(mode==='camera'){
  first=rows.length-1;
  while(first>0&&rows[first-1].t>=rows.at(-1).t-60)first--;
 }
 if(!eyeChartRequest)eyeChartRequest=requestAnimationFrame(()=>{
  eyeChartRequest=null;
  drawEyeChart();
 });
 const left=rows[first].t,dt=rows.length>first+1?(rows.at(-1).t-left)/(rows.length-first-1):.04;
 const x=t=>(t-left)/(rows.at(-1).t+dt-left)*w;
 ctx.fillStyle='#efeff1';for(let j=0;j<5;j++)ctx.fillRect(0,j*24+5,w,14);
 rows.slice(first).forEach((r,i)=>{
  let start=x(r.t),end=x(rows[first+i+1]?.t??(r.t+dt));
  const isDown=z=>z==null||['side','left','right'].includes(z)?null:['down','panel'].includes(z);
  [isDown(r.a),isDown(r.b),r.view?r.phone:null,r.eye,r.mouth].forEach((v,j)=>{
   if(v===false)return;
   ctx.fillStyle=v?'#4c4d53':'#bdbec4';ctx.fillRect(start,24*j+5,Math.max(.7,end-start+.2),14);
  });
 });
 ctx.fillStyle='#e4752f';ctx.fillRect(Math.min(w-2,x(rows[pos].t)),0,2,h);
}
function drawEyeChart(){
 if(!rows.length||document.body.classList.contains('focus'))return;
 const {ctx,w,h}=surface(eyeChart);
 const left=52,right=w-9,top=10,bottom=h-87;
 const recording=mode!=='camera';
 if(right<=left)return;
 const last=rows.at(-1);
 const firstTime=recording?rows[0].t:Math.max(rows[0].t,last.t-60);
 const lastTime=Math.max(last.t,firstTime+.1);
 const span=lastTime-firstTime,plotWidth=right-left;
 const x=t=>left+((t-firstTime)/span)*plotWidth;
 const y=d=>bottom-d*(bottom-top);
 const laneY=lane=>bottom+15+17*lane;
 const d=rows[pos].d;
 $('eye-chart-value').textContent=d==null?'—':fmt(100*d,1)+' %';
 $('eye-chart-value').title=d==null?'Недостаточно измерений':'Доля на выбранном кадре';
 eyeChart.classList.toggle('scrubbable',recording&&!working);
 eyeChartView={left,right,firstTime,lastTime,markers:[]};

 ctx.font='12px Segoe UI';
 ctx.textBaseline='middle';
 ctx.fillStyle='#5f6168';
 ctx.textAlign='right';
 for(const value of [0,.25,.5,.75,1]){
  const py=y(value);
  ctx.fillText(Math.round(value*100)+'%',left-7,py);
  ctx.fillStyle='#e6e6e8';
  ctx.fillRect(left,py,plotWidth,1);
  ctx.fillStyle='#5f6168';
 }
 for(const {lane,label} of Object.values(eyeChartKinds)){
  const py=laneY(lane);
  ctx.fillText(label,left-7,py);
  ctx.fillStyle='#f0f0f2';
  ctx.fillRect(left,py-4,plotWidth,8);
  ctx.fillStyle='#5f6168';
 }
 const interval=span/Math.max(1,Math.floor(plotWidth/75));
 const unit=10**Math.floor(Math.log10(interval));
 const step=unit*([1,2,5,10].find(v=>v*unit>=interval));
 ctx.textAlign='center';
 for(let i=Math.ceil(firstTime/step);i*step<=lastTime;i++){
  const t=i*step,px=x(t);
  const tick=fmt(t,step<1?Math.ceil(-Math.log10(step)):0)+' с';
  const half=ctx.measureText(tick).width/2;
  ctx.fillText(tick,Math.min(w-half,px),h-7);
 }

 ctx.save();
 ctx.beginPath();
 ctx.rect(left,0,plotWidth,h-19);
 ctx.clip();
 ctx.lineWidth=2;
 ctx.strokeStyle='#393a3e';
 ctx.fillStyle=ctx.strokeStyle;
 ctx.beginPath();
 let previous,hasData=false;
 const start=rowAt(firstTime);
 for(let i=Math.max(0,start-1);i<rows.length;i++){
  const r=rows[i];
  if(r.d==null){previous=null;continue}
  if(r.t>=firstTime)hasData=true;
  const px=x(r.t),py=y(r.d);
  if(previous&&r.t-previous.t<=.5)ctx.lineTo(px,py);
  else{
   ctx.moveTo(px,py);
   ctx.fillRect(px-1,py-1,2,2);
  }
  previous=r;
 }
 ctx.stroke();

 const selectedTime=rows[pos].t;
 ctx.fillStyle='#a1a1aa';
 ctx.fillRect(Math.min(right-1,x(selectedTime)),top,1,bottom-top);
 if(!hasData){
  ctx.fillStyle='#5f6168';
  ctx.fillText('Недостаточно измерений',(left+right)/2,(top+bottom)/2);
 }
 const current=finishedAt?[]:Object.values(last.active);
 for(const event of events.concat(current)){
  const track=eyeChartKinds[event.kind];
  if(!track||event.alert==null)continue;
  const py=laneY(track.lane);
  const end=event.end??last.t;
  if(event.kind!=='B'&&end>=firstTime){
   ctx.fillStyle='#686973';
   ctx.fillRect(x(Math.max(firstTime,event.start)),py-3,Math.max(1,x(end)-x(Math.max(firstTime,event.start))),6);
  }
  if(event.alert<firstTime||event.alert>lastTime)continue;
  const px=Math.min(right-4,Math.max(left+4,x(event.alert)));
  ctx.fillStyle='#a34a10';
  ctx.beginPath();
  ctx.moveTo(px,py-6);ctx.lineTo(px-4,py+4);ctx.lineTo(px+4,py+4);
  ctx.fill();
  eyeChartView.markers.push({x:px,y:py,t:event.alert,label:track.warning});
 }
 ctx.restore();
}
function rowAt(t){
 let lo=0,hi=rows.length-1;
 while(lo<hi){
  const mid=(lo+hi)>>1;
  if(rows[mid].t<t)lo=mid+1;else hi=mid;
 }
 return lo;
}
function eyeMarker(event){
 let nearest,best=8;
 for(const marker of eyeChartView?.markers??[]){
  const distance=Math.hypot(event.offsetX-marker.x,event.offsetY-marker.y);
  if(distance<best){nearest=marker;best=distance}
 }
 return nearest;
}
function hideEyeChartHint(){$('eye-chart-hint').hidden=true}
eyeChart.onpointerleave=hideEyeChartHint;
eyeChart.onpointermove=event=>{
 const marker=eyeMarker(event);
 if(!marker)return hideEyeChartHint();
 const hint=$('eye-chart-hint');
 hint.textContent=marker.label+' · '+stamp(marker.t);
 hint.hidden=false;
};
eyeChart.onclick=event=>{
 if(working||mode==='camera'||!eyeChartView||!rows.length)return;
 const {left,right,firstTime,lastTime}=eyeChartView;
 const fraction=Math.min(1,Math.max(0,(event.offsetX-left)/(right-left)));
 const t=eyeMarker(event)?.t??(firstTime+fraction*(lastTime-firstTime));
 pause();
 show(rowAt(t));
};
function cameraProgress(r){
 const p=r.progress;
 const panel=document.querySelector('.eventread');
 panel.classList.toggle('calibrating',!!p);
 $('flag').classList.toggle('calibrating',!!p);
 const title=panel.querySelector('small');
 title.textContent='Время отвода · Б';
 if(!p)return;
 const switched=p.stage!==r.cal;
 const prompt=instructions[p.stage];
 const count=switched&&p.stage?0:p.count;
 const seconds=switched&&p.stage?0:p.seconds;
 const percent=Math.min(1, count/p.required, seconds/2);
 title.textContent=p.stage?'Калибровка':'Готово';
 $('elapsed').textContent='Кадры '+Math.min(count,p.required)+' / '+p.required+' · '+fmt(Math.min(2,seconds),1)+' с';
 $('fill').style.width=(100*percent)+'%';
 $('flag').hidden=false;
 $('flag').textContent=p.stage?prompt:'Калибровка завершена';
 const hints={scene:'Проверьте освещение и объектив.',face:'Расположите лицо в центре выбранной области.',small:'Придвиньтесь ближе к камере.',multiple:'Оставьте в области водителя одно лицо.',eyes:'Убедитесь, что глаза видны без бликов.',pose:'Держите голову прямо, не меняйте ракурс.'};
 $('target').textContent=!p.stage?'Начинаем анализ.':p.retry&&p.usable?p.retry:!p.usable?(hints[r.reason]||'Держите лицо и глаза в кадре.'):
   count<p.required?'Дождитесь пяти подходящих кадров.':'Удерживайте взгляд до завершения этапа.';
}
function show(index){
 if(!rows.length)return;
 pos=Math.min(rows.length-1,Math.max(0,+index));
 const r=rows[pos];$('seek').max=rows.length-1;$('seek').value=pos;
 if(mode==='demo'||(mode==='file'&&(movie.error||!movie.videoWidth))){
  let f=r.jpg;for(let i=pos-1;!f&&i>=0;i--)f=rows[i].jpg;
  if(f){still.hidden=false;movie.hidden=true;still.src='data:image/jpeg;base64,'+f}
 }else if(mode==='file'){
  movie.hidden=false;still.hidden=true;movie.currentTime=r.t+.0001;
 }
 $('clock').textContent=stamp(r.t);
 $('frame').textContent='Кадр '+r.i;$('speed').textContent=(r.provider?r.provider+' · ':'')+fmt(r.ms,0)+' мс';
 const active=r.active.B;
 if(!r.cal||!options.extended)$('method').textContent='YOLO11'+r.model+' · '+(options.enhanced?'Сглаживание и проверка телефона':'Базовый режим');
 if(options.extended&&mode==='camera'&&r.cal)$('method').textContent='Калибровка · '+(Object.keys(refs).length)+' из 6 направлений готовы';
 else if(options.extended&&mode==='camera')$('method').textContent+=' · 6 направлений';
 const gu=$('gauges');gu.replaceChildren();
 function metric(label,value,extra,style=''){
  const el=document.createElement('div');el.className='reading';
  for(const [tag,s] of [['small',label],['b',value],['p',extra]]){
   const item=document.createElement(tag);item.textContent=s;if(tag==='b')item.className=style;el.append(item)
  }gu.append(el)
 }
 metric('А · По голове',zones[r.a]||'Нет оценки','Наклон '+deg(r.head?.[1]),['down','panel'].includes(r.a)?'warn':'');
 metric('Б · По взгляду и голове',zones[r.b]||'Нет оценки','Наклон взгляда '+deg(r.gaze?.[1]),['down','panel'].includes(r.b)?'warn':'ok');
 metric('Поворот головы',deg(r.head?.[0]),'Взгляд '+deg(r.gaze?.[0]));
 let phone=(r.confirmed||[]).find(p=>p.area==='driver');
 metric('Телефон',r.cal||r.view===false?'Нет оценки':phone?'Обнаружен':'Не найден',phone?'Уверенность '+fmt(phone.score):'В области водителя',phone?'warn':'');
 const eyeMethod=r.eye_mode||options.eye_mode;
 const disputed=eyeMethod==='context'&&r.eye_states?.ear===true&&r.eye===null;
 const eyeInfo=disputed?'Спорное закрытие при взгляде или наклоне вниз':r.eye_states ? (eyeMethod!=='cnn'&&!r.eye_base?'Калибровка век · смотрите вперёд':
   (eyeMethod==='ear'?'EAR '+r.lid_ear.map(v=>fmt(v)).join(' / '):
   'Оценка закрытия · '+r.p_closed.map(v=>v==null?'—':Math.round(v*100)+' %').join(' / '))) :
   'EAR '+r.ear.map(v=>fmt(v)).join(' / ');
 metric(eyeMethod==='legacy'?'Глаза':'Глаза · '+eyeNames[eyeMethod],eyeText(r.eye),eyeInfo);
 metric('Рот',r.mouth==null?'Нет оценки':r.mouth?'Открыт':'Закрыт','MAR '+fmt(r.mar));
 $('elapsed').textContent=fmt(active?.observed||0)+' / '+fmt(options.limit,1)+' с';
 $('fill').style.width=Math.min(100,(active?.observed||0)*100/options.limit)+'%';
 $('target').textContent=active?'В · '+(active.target==='phone'?'Возможна связь с телефоном':'Цель неясна')+' · q = '+fmt(active.q):'В · '+(r.phone?'Телефон виден, связи с отводом нет':'Связь с телефоном не установлена');
 const alerts=Object.values(r.active).filter(e=>e.alert!=null&&e.kind!=='A');
 const flag=r.cal?instructions[r.cal]:alerts.map(e=>({B:'Отвод взгляда',eyes:'Длительное закрытие глаз',mouth:'Возможный зевок'})[e.kind]).join(' · ')||reasons[r.reason];
 $('flag').textContent=flag||'';$('flag').hidden=!flag;
 cameraProgress(r);warnOnce([...alerts,...r.events.filter(e=>e.alert!=null&&e.kind!=='A')]);
 $('brief').textContent=$('flag').hidden?(zones[r.b]||'Нет оценки'):$('flag').textContent;
 $('brief').classList.toggle('warn',!!alerts.length);overlay(r);chart();
}
function renderLog(){
 const el=$('events');el.replaceChildren();let visible=0;
 for(const e of [...events].sort((a,b)=>a.start-b.start)){
  if($('filter').value==='long'&&e.observed<.15&&e.alert==null)continue;
  if($('filter').value==='warn'&&e.alert==null)continue;
  let tr=document.createElement('tr');visible++;
  const target=e.kind==='B'?((e.target==='phone'?'Возможна':'Неясна')+' · q = '+fmt(e.q)):'—';
  for(const value of [labels[e.kind],stamp(e.start),stamp(e.end),stamp(e.observed),e.alert==null?'—':stamp(e.alert),target,(e.left_cut?'Открытое начало · ':'')+stops[e.stop]]){
   let td=document.createElement('td');td.textContent=value;tr.append(td)
  }
  if(mode!=='camera'){tr.tabIndex=0;tr.onclick=()=>{pause();show(rows.findIndex(r=>r.t>=e.start))};tr.onkeydown=ev=>{if(ev.key==='Enter')tr.click()}}
  el.append(tr)
 }
 if(!visible)el.innerHTML='<tr><td colspan="7">Нет завершённых эпизодов для этого фильтра</td></tr>';
}
function receive(r){
 if(r.error)throw Error(r.error);
 if(r.meta){meta=r.meta;if(meta.refs)refs=meta.refs;$('name').textContent=meta.name||$('name').textContent;return}
 events.push(...r.events);
 if(r.done){renderLog();archive();finishedAt=new Date();chart();$('report').hidden=!rows.some(x=>!x.cal);return}
 if(r.refs)refs=r.refs;
 if(mode==='camera'&&r.progress&&!r.progress.stage&&device)$('remember').hidden=false;
 rows.push(r);
 if(mode==='demo')return;
 if(mode==='camera'||rows.length%3===1||r.events.length){show(rows.length-1);if(r.events.length)renderLog()}
 $('status').textContent=r.cal?'Калибровка…':'Обработано '+rows.length+(meta.frames?' из '+meta.frames:'');
 if(mode==='camera'){
  const n=refs.forward?.n;
  const summary=options.extended?'Шесть направлений':options.down?'Два направления':'Взгляд вперёд';
  $('calibration').textContent=r.progress?.stage
   ? (r.progress.retry?'Повторяем этап. '+r.progress.retry:'Удерживайте взгляд от 2 с. Нужно 5 устойчивых измерений.')
   : summary+(n?' · Опорных кадров вперёд '+n:'')+' · Последние 60 с';
  if(r.progress&&!r.progress.stage)$('status').textContent='Калибровка завершена';
  if(!r.cal&&rows.length>=5){
   const recent=rows.slice(-5);
   const slow=recent.slice(1).every((v,i)=>v.t-recent[i].t>.5);
   notice(slow?'Кадры поступают реже двух раз в секунду. Измерение длительности прерывается. Проверьте подключение камеры или загрузите запись.':'');
  }
  return;
 }
 if(r.calibration_note)meta.calibrationNote=r.calibration_note;
 $('calibration').textContent=meta.calibrationNote||(options.down?'Калибровка по двум направлениям · 2 + 2 с':'Взгляд вперёд · Первые 2 с')+(refs.forward?' · Опорных кадров вперёд '+refs.forward.n:'');
}
async function load(kind,uid,file){
 const demo=kind==='demo';
 reset(kind,demo?'DriverMVT':file.name);
 controller=new AbortController();
 try{
  if(file){objectURL=URL.createObjectURL(file);movie.src=objectURL}
  const response=await fetch((demo?'/demo/'+uid:'/file')+'?'+new URLSearchParams(options),
   {method:demo?'GET':'POST',body:file||undefined,headers:demo?{}:{'Content-Type':'application/octet-stream'},signal:controller.signal});
  if(!response.ok)throw Error((await response.json()).detail||'Не удалось открыть источник.');
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();let buf='',done=false;
  while(true){
   const part=await reader.read();if(part.done)break;
   const strings=(buf+part.value).split('\n');buf=strings.pop();
   for(const line of strings)if(line.trim()){const r=JSON.parse(line);receive(r);if(r.done)done=true}
  }
  if(!done||!rows.length)throw Error('Обработка прервана');
  if(demo){
   $('subtitle').textContent=uid==='4376'?'DriverMVT  ·  Водитель 5  /  Взгляд и телефон':'DriverMVT  ·  Водитель 1  /  Зевок и прищур';
   $('calibration').textContent=uid==='4376'?'Калибровка по кадрам 278–286 и 287–338 этого же фрагмента. Демо показывает работу метода, независимая оценка требует других записей.':'Кадры 920–979 использованы для настройки. Признаки открытия рта и закрытия глаз регистрируются отдельно.';
   if(uid==='4132'){
    $('subtitle').textContent='DriverMVT  ·  Водитель 4  /  Проверка детектора на бутылке';
    $('calibration').textContent='Оценка предмета без настройки зон взгляда. Сравните кадр 1205 с фильтрами и без них при пороге 0,25. Для век использована общая опора EAR 0,30.';
   }
  }else if(movie.error)notice('Браузер не воспроизводит этот формат. Показаны опорные кадры с шагом 10. Для точного просмотра используйте MP4 с H.264.');
  $('calibration').textContent+=' Порог телефона '+fmt(options.confidence)+'.';
  state(false,rows.length+' кадров · Готово');show(demo?(uid==='4376'?45:uid==='4132'?70:138):0);
 }catch(e){state(false,'Остановлено');if(e.name!=='AbortError')notice(e.message);if(rows.length)show(rows.length-1);renderLog()}
}
function save(kind){
 if(!rows.length)return;
 let body;
 if(kind==='json')body=JSON.stringify({name:$('name').textContent,mode,options,refs,events,rows:rows.map(({jpg,...r})=>r)},null,1);
 else body='\ufeff'+[['кадр','время_с','A','Б','поворот','наклон','взгляд_X','взгляд_Y','EAR_1','EAR_2','MAR','глаза_закрыты','рот_открыт','телефон','видимость_области','q','D30','обработка_мс','пропуск','калибровка','А_до_сглаживания','Б_до_сглаживания','рамки_до_проверки','режим','модель','метод_век','EAR_уточн_1','EAR_уточн_2','оценка_закрытия_1','оценка_закрытия_2','закрыты_EAR','закрыты_сеть','закрыты_вместе'],...rows.map(r=>[r.i,r.t,r.a,r.b,r.head?.[0],r.head?.[1],r.gaze?.[0],r.gaze?.[1],...r.ear,r.mar,r.eye,r.mouth,r.phone,r.view,r.active.B?.q,r.d,r.ms,r.reason,r.cal,r.raw_a,r.raw_b,r.phones.length,r.provider,r.model,options.eye_mode,...(r.lid_ear||[null,null]),...(r.p_closed||[null,null]),r.eye_states?.ear,r.eye_states?.cnn,r.eye_states?.hybrid])].map(a=>a.map(x=>typeof x==='number'?String(x).replace('.',','):x).join(';')).join('\r\n');
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([body],{type:'application/'+kind}));link.download='DriverLab-'+Date.now()+'.'+kind;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
$('save').onclick=()=>save('csv');$('json').onclick=()=>save('json');
$('choose').onclick=()=>$('file').click();
$('file').onchange=e=>{const f=e.target.files[0];if(f)load('file',null,f);e.target.value=''};
$('examples').onchange=e=>{if(e.target.value)load('demo',e.target.value);e.target.value=''};
$('filter').onchange=renderLog;$('seek').oninput=e=>{pause();show(e.target.value)};
$('prev').onclick=()=>{pause();show(pos-1)};$('next').onclick=()=>{pause();show(pos+1)};
$('play').onclick=()=>{if(player)return pause();if(!rows.length)return;
 if(pos===rows.length-1)show(0);$('play').textContent='Ⅱ';
 function tick(){if(pos===rows.length-1)return pause();player=setTimeout(()=>{show(pos+1);tick()},1000*(rows[pos+1].t-rows[pos].t))}tick()};
timeline.onclick=e=>{if(!working&&mode!=='camera'&&rows.length){pause();const t=rows[0].t+e.offsetX/timeline.clientWidth*(rows.at(-1).t-rows[0].t);show(rows.findIndex(r=>r.t>=t))}};
still.onload=movie.onloadedmetadata=()=>overlay(rows[pos]);
window.onresize=()=>{if(mode!=='camera'||stream)overlay(rows[pos]);chart()};
$('prefs').onclick=()=>{$('eyeMode').value=saved.eye_mode;$('eyeMode').onchange();$('model').value=saved.model;$('extended').checked=saved.extended;$('enhanced').checked=saved.enhanced;$('confidence').value=saved.confidence;$('limit').value=saved.limit;$('bridge').value=saved.bridge;$('roi').value=saved.roi;$('holder').value=saved.holder;$('down').value=saved.down?'yes':'no';$('settings').showModal()};
$('form').onsubmit=e=>{e.preventDefault();const p=settings();if(p.holder){const v=p.holder.split(',').map(Number);if(v.length!==4||!v.every(x=>x>=0&&x<=1)||v[2]-v[0]<.03||v[3]-v[1]<.03)return alert('Укажите четыре координаты от 0 до 1 в порядке слева направо, сверху вниз.')}saved=p;$('settings').close()};
document.querySelectorAll('.cancel').forEach(el=>el.onclick=()=>el.closest('dialog').close());

let previewStream,camSerial=0;
function releasePreview(){camSerial++;previewStream?.getTracks().forEach(t=>t.stop());previewStream=null;$('check').srcObject=null}
async function preview(deviceId){
 releasePreview();const id=camSerial;
 $('start').disabled=true;$('hint').textContent='Разрешите доступ к камере в браузере.';
 try{
  const s=await navigator.mediaDevices.getUserMedia({video:{deviceId:deviceId?{exact:deviceId}:undefined,width:{ideal:960},height:{ideal:720}},audio:false});
  if(id!==camSerial||!$('camdlg').open){s.getTracks().forEach(t=>t.stop());return}
  previewStream=s;$('check').srcObject=s;await $('check').play();
  const sources=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
  const current=s.getVideoTracks()[0].getSettings().deviceId;
  $('devices').replaceChildren(...sources.map((d,i)=>new Option(d.label||'Камера '+(i+1),d.deviceId,false,d.deviceId===current)));
  fillProfiles();$('start').disabled=false;$('hint').textContent='Смотрите вперёд до завершения калибровки.'+(saved.extended?' Затем следуйте подсказкам для остальных пяти направлений.':saved.down?' По подсказке переведите взгляд вниз.':' Для более точного анализа выберите «Вперёд, затем вниз» в настройках.');
 }catch(e){if(id===camSerial){releasePreview();$('hint').textContent='Камера недоступна. Проверьте подключение и разрешения браузера.'}}
}
$('camera').onclick=()=>{pause();$('camdlg').showModal();preview()};
$('devices').onchange=()=>preview($('devices').value);
$('camdlg').onclose=releasePreview;
$('start').onclick=async()=>{
 if(!previewStream)return;
 device=$('devices').value;
 const profile=profiles().find(p=>p.id===$('profiles').value&&p.device===device&&p.roi===saved.roi);
 const s=previewStream;previewStream=null;$('camdlg').close();
 reset('camera','Камера · '+s.getVideoTracks()[0].label);stream=s;
 if(profile){refs=profile.refs;options.down=!!refs.down;options.extended=!!refs.panel}
 movie.srcObject=s;movie.hidden=false;movie.autoplay=true;
 try{await movie.play()}catch{closeVideo();state(false,'Ошибка');return notice('Не удалось запустить видео.')}
 const cvs=document.createElement('canvas'),ctx=cvs.getContext('2d');
 const scale=Math.min(1,960/Math.max(movie.videoWidth,movie.videoHeight));
 cvs.width=Math.round(movie.videoWidth*scale);cvs.height=Math.round(movie.videoHeight*scale);
 const sock=ws=new WebSocket('ws://'+location.host+'/camera');let origin,ended=false;
 function frame(){
  if(!stream||ws!==sock||sock.readyState!==1)return;
  const t=(performance.now()-origin)/1000;
  ctx.drawImage(movie,0,0,cvs.width,cvs.height);
  cvs.toBlob(b=>{
   if(!stream||ws!==sock||sock.readyState!==1)return;
   if(!b){setTimeout(frame,100);return}
   sock.send(new Blob([new Float64Array([t]),b]))
  },'image/jpeg',.88)
 }
 sock.onopen=()=>{sock.send(JSON.stringify({...options,profile:profile?.refs}));origin=performance.now();frame()};
 sock.onmessage=e=>{if(ws!==sock)return;try{let r=JSON.parse(e.data);if(!stream&&!r.done){if(!r.error)receive(r);return}receive(r);if(r.done){ended=true;sock.close()}else if(r.reason==='scene'){setTimeout(frame,90)}else frame()}catch(error){notice(error.message);sock.close()}};
 sock.onclose=()=>{if(sock!==ws)return;ws=null;closeVideo();surface(boxes);$('sound').hidden=true;$('brief').textContent='Камера отключена';$('brief').classList.remove('warn');$('flag').hidden=true;$('calibration').textContent='Камера отключена.';state(false,'Камера отключена');renderLog();if(!ended&&$('notice').hidden)notice('Соединение с камерой прервано.')};
 s.getVideoTracks()[0].onended=()=>{if(ws===sock)$('stop').click()};
};
$('stop').onclick=()=>{if(mode==='camera'){closeVideo();surface(boxes);if(ws?.readyState===1)ws.send(new ArrayBuffer(0));else if(ws)ws.close();else state(false,'Камера отключена')}else controller?.abort()};
window.addEventListener('pagehide',()=>{releasePreview();closeVideo();ws?.close();controller?.abort()});
async function init(){
 await listModels();
 $('welcome').hidden=false;
 try{
  const response=await fetch('/examples');
  if(!response.ok)return;
  const ids=await response.json();
  if(!ids.length)return;
  const select=$('examples');
  for(const opt of Array.from(select.options))if(opt.value&&!ids.includes(opt.value))opt.remove();
  select.hidden=false;
  if(!mode&&!$('camdlg').open&&!$('settings').open)load('demo',ids[0]);
 }catch{
  // Local samples are optional. Uploads and cameras work without DriverMVT.
 }
}
init();
