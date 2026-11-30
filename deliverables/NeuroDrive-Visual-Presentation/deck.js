/* NeuroDrive visual presentation. All model values originate in evidence.js. */
(() => {
  'use strict';
  const D = window.NEURODRIVE;
  if (!D) { document.body.innerHTML = '<p style="padding:40px">The evidence file is missing. Keep evidence.js and the assets folder beside index.html.</p>'; return; }
  const $ = id => document.getElementById(id);
  const $$ = selector => [...document.querySelectorAll(selector)];
  const C = {fg:'#f3f3ed', muted:'#9b9fa5', line:'#292c2f', lime:'#cbff64', cyan:'#70deec', amber:'#ffb572', red:'#ff827c'};
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fmt = (v, n=3) => Number(v).toFixed(n);
  const signed = (v, n=3) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(n);
  const mean = array => array.reduce((a,b)=>a+b,0)/array.length;
  const modelNames = {always_straight:'Always straight', train_mean:'Training mean', random_forest:'Random Forest', cnn_baseline:'Baseline CNN', cnn_augmented:'Augmented CNN', cnn_lstm:'CNN-LSTM'};
  const slides = $$('.slide');
  const notes = [
    'Introduce NeuroDrive as a steering-prediction study with a later city-driving extension. All imagery comes from our simulator. The background is an actual CNN drive by an earlier checkpoint, which failed another required case. The team’s individual model ownership still needs accurate documentation before submission.',
    'Our original research target is a normalized steering command. A camera image, measured speed and navigation instruction enter the model. We compare predictions with recorded expert commands on held-out routes. This is different from letting a learned controller drive, where its actions change future observations.',
    'The project began with CARLA feasibility work. The available Mac supported the pinned MetaDrive source installation, so we recorded data there. We then completed a frozen comparison before adding intersections and moving traffic as a separate research extension. The proposal originally named Udacity; explain the change at the check-in.',
    'The original corpus contains 7,229 retained camera observations across 14 route identities. Eight routes train, three select checkpoints and three test. We keep routes together and remove exact cross-partition raw and processed image matches. Route identities can still share procedural road motifs, so we do not claim full semantic independence.',
    'For the original comparison, remove the top 30 image rows, resize the remaining RGB image to 96 by 48, and scale pixels by one over 255 minus one half. All models use speed divided by 30 and one-hot navigation. These original straight and curved roads all have forward navigation labels. The city input pipeline is separate.',
    'Trace the actual saved CNN architecture. Three strided convolutions with ELU activations produce progressively smaller spatial maps. Adaptive average pooling gives 256 values and a dense layer learns 64 features. Concatenate four speed/navigation values, use a 32-unit layer, and predict steering. Training scales targets by five; reported commands divide the output by five.',
    'These maps are actual post-ELU values from the saved baseline or augmented CNN. Change the image and compare the responses. We show eight channels per layer after spatial downsampling and normalize each map separately so its structure is visible. This is not an object detector, attention explanation or saliency proof.',
    'Play or scrub a held-out recorded route. Each mark is a saved prediction on the same observation. White marks show the expert command. The CNN-LSTM alone receives five images; the other models use the current image. This replays offline inference. It is not a video of every model controlling the car.',
    'The classical model uses 620 engineered features: 384 RGB cell means, 112 vertical gradients, 120 horizontal gradients and four auxiliary inputs. We show actual tests along the first saved tree’s path, then its actual leaf. All 160 saved trees vote and their arithmetic mean produces the ensemble prediction.',
    'The CNN-LSTM uses the same type of visual encoder to turn each image into 64 values. A 48-unit LSTM processes five observations spanning 0.4 seconds. Step through the actual hidden state and mean gates. The presentation independently expands the saved LSTM recurrence and verifies the final prediction against native inference. It resets memory for each window.',
    'The improvement experiment changes horizontal reflection while keeping architecture, seed, optimizer and endpoints fixed. A reflected training image gets the opposite steering label and swapped left/right instructions. The reflected visualization illustrates the training transformation; it is not a claim that network outputs are exactly reflection-equivariant. Route-MAE fell from 0.05566 to 0.03197 in this single-seed experiment.',
    'Validation route-macro MAE chose the augmented CNN before test scoring. Compare the six approaches, including two trivial references, using the exact saved test metrics. Route-MAE weights routes equally. Turning MAE considers expert commands with absolute value at least 0.05. No statistical significance or broad generalization follows from three test routes and one training seed.',
    'Sixteen near-saturated expert commands account for 82.66 percent of the augmented CNN’s squared test error. We retain them in every reported metric. This motivates inspecting recovery and transition behavior. We cannot infer that labels are wrong from the error alone. The pictured example is the largest augmented-CNN absolute error and is deliberately selected for diagnosis.',
    'Now distinguish actual feedback driving. The selected augmented CNN and always-straight reference each drive the three empty test routes with the same speed-only controller. The CNN arrives on two routes and leaves the road on one; zero steering fails all three. The animated lines reconstruct logged positions. There is one run per route and model, so these are bounded outcomes rather than robust rates.',
    'Play the genuine Market District recording. Independent7 uses learned route steering plus a camera-based speed/stop controller, with map/navigation assistance. It arrives in 116.9 simulated seconds with up to 14 moving vehicles observed. Playback is twice recorded simulation speed. This is one development success from a checkpoint that later fails the known-route regression.',
    'The latest city architecture separates steering from traffic timing. A Conv1D network receives five ego-relative planned lane points. A temporal multiview Conv2D network receives front, left and right camera histories plus current speed, turn and causal navigation. The latest FullPixel12 model has 527,090 combined parameters. No NPC world state or runtime expert enters its evaluation.',
    'Play the actual route inputs from FullPixel12’s final known-route drive. We recompute every displayed steering output from the frozen route weights and match the native action log within 0.00001. This branch was trained on 50,000 synthetic paths using training-only pure-pursuit labels and separately validated on 10,000 paths. Runtime steering comes from the learned CNN.',
    'These are new offline forward passes of the frozen final traffic CNN on recorded speed-assisted reference states, not autonomous drives. Front, left and right each contribute five real past images at minus 2, minus 1, minus 0.4, minus 0.2 and zero seconds. The network predicts normalized desired speed and stop logit. The fixed proportional tracker converts desired speed into throttle or brake.',
    'The strongest earlier coverage belongs to one Independent7 checkpoint: twelve arrivals and one regression collision. All twelve multi-route and traffic cases arrive, but the original known-route check fails at 43.7 seconds. It is therefore rejected. Two later traffic failures become mandatory development checks, expanding the current gate to fifteen. No model may combine its passes with another model’s.',
    'FullPixel12 trains both RGB encoders and all maneuver heads for six epochs in 22.2 minutes. Training loss decreases, but validation missed stops rise from 32.6 to 39.9 percent. The validation-selected epoch one and predeclared final epoch six both collide on the first required drive. Testing stops early after rejection; the remaining cases are skipped, not recorded failures.',
    'Play the final twelve seconds of the actual failed drive. The final model reaches 86.8 percent route progress and collides at 89.7 simulated seconds. It still requests 12.1 km/h and positive throttle in the final log. A truck is alongside on the left. The frame alone cannot establish responsibility or the correct earlier avoidance action. Keep the failed outcome visible.',
    'We can defend the data pipeline, frozen classical/deep comparison, measured augmentation result and recorded driving trials. We cannot yet defend reliable city traffic handling. One checkpoint must arrive on all fifteen development cases before the three untouched final layouts open. Fictional roads, fixed simulator conditions and no pedestrians limit the scope. Real-vehicle behavior is untested.',
    'For Week 14, prepare the short baseline progress writeup and demonstrate the baseline at the start of lab. Week 15 has the ten-minute presentation and Friday notebook submission. Every team member must genuinely create a comparison model and receive accurate credit. The notebook needs all required code, EDA, model analysis and citations. City perfection is not a stated prerequisite for the baseline check-in.',
    'This descriptive histogram shows all 7,229 retained expert commands across the original train, validation and test partitions. Near-straight labels have absolute value below 0.05. Turning labels account for the remaining observations. We report turning error separately and compare against always-straight because an aggregate error alone can hide weak turning behavior. The display does not change any fitting or selection decision.',
    'Each tile represents one saved development-summary file. Select it to inspect the number of recorded arrivals, required case count and latest recorded outcome. Required suites grew as previously reserved cases became development and more traffic checks exposed failures. These changing denominators prevent a direct success-rate comparison. Fail-fast testing leaves unattempted cases, not additional measured failures. This appendix is a ledger, not a ranking.',
    'Use these bundled JSON evidence files to inspect the underlying results and source hashes. Everything runs offline once the folder is extracted. The architecture geometry is schematic, activation and memory values are real computations, inference animations replay frozen predictions, path animations reconstruct logged positions, and the videos are native simulator recordings. No training was performed for this presentation.'
  ];
  let current = 0, exampleIndex = 2, cnnKind = 'cnn_augmented', layerIndex = 0;
  let replayIndex = 0, replayTimer = null, routeIndex = 0, routeTimer = null;
  let forestIndex = 1, lstmExample = 2, lstmStep = 0, preIndex = 2, augmentFlip = false;
  let trafficIndex = 0, selectedMetric = 'route_macro_mae', closedAnimation = 1;
  let closedStart = 0, closedRAF = 0;
  let beat = 0, motionRAF = 0, motionToken = 0, motionBusy = false, trafficTimer = null;
  let forestDepth = 0, forestVotesProgress = 0, lossProgress = 1, missedProgress = 1;
  let cnnProgress=1,cnnAutoRAF=0,cnnAutoActive=false;
  const cnnPictures=new Map(),cnnMaps=new Map();
  const builds = [
    ['Research overview'],
    ['Recorded camera observation','Learned steering output'],
    ['Simulation','Verified data','Trained models','Closed-loop driving','City extension'],
    ['Eight training routes','Three validation routes','Three test routes'],
    ['Raw RGB observation','Crop and resize','Normalized tensor and context'],
    ['RGB input','Convolution 1','Convolution 2','Convolution 3','Pool and encode','Fuse speed and navigation','Steering output'],
    ['Recorded observation','First-layer activations','Second-layer activations','Third-layer activations'],
    ['Recorded observation and expert','Random Forest prediction','Baseline CNN prediction','Augmented CNN prediction','CNN-LSTM prediction','Play recorded predictions'],
    ['Engineered features','First tree decision','Second tree decision','Third tree decision','Actual leaf prediction','All 160 tree predictions','Ensemble mean'],
    ['Memory update 1 of 5','Memory update 2 of 5','Memory update 3 of 5','Memory update 4 of 5','Final memory and steering'],
    ['Original training observation','Reflect image and steering label','Measured improvement'],
    ['Trivial references','Random Forest','Baseline CNN','CNN-LSTM','Augmented CNN'],
    ['Recorded error example','Expert and model commands','Squared-error concentration'],
    ['Shared test conditions','Replay logged paths','Native driving outcomes'],
    ['Actual city recording','Play the CNN drive','Recorded arrival and limitation'],
    ['Planned lane points','Route CNN encoding','Learned steering','Camera histories','Traffic CNN encoding','Learned speed and stop'],
    ['Five planned lane points','Learned steering output','Replay recorded route inputs','End of the recorded sequence'],
    ['Synchronized cameras','Five past observations per view','Learned target speed','Learned stop probability','Throttle or brake','Play recorded reference states'],
    ['The required development cases','Twelve recorded arrivals','The failed regression'],
    ['FullPixel12 training','Training loss falls','Missed stops persist','Native collision outcomes'],
    ['Recorded final scene','Watch the final 12 seconds','Inspect the final action'],
    ['Established results','Remaining traffic challenge'],
    ['Week 14 baseline check-in','Week 15 presentation','Final notebook submission'],
    ['Recorded steering distribution','Near-straight label share','Turning coverage'],
    ['Explore the recorded experiments'],
    ['Evidence and methods']
  ];

  function stopMotion(){
    motionToken++;cancelAnimationFrame(motionRAF);cancelAnimationFrame(closedRAF);
    cancelAnimationFrame(cnnAutoRAF);cnnAutoActive=false;
    if($('cnn-play'))$('cnn-play').textContent='▶ Play full forward pass';
    if($('network-signal'))$('network-signal').style.opacity='0';
    if(trafficTimer)clearInterval(trafficTimer);trafficTimer=null;
    motionBusy=false;stopReplay();stopRoute();
    $$('video:not([data-autoplay])').forEach(v=>v.pause());
  }
  function motion(duration, draw){
    const token=motionToken, start=performance.now();motionBusy=!reduced;updateBuildCue();
    function frame(now){
      if(token!==motionToken)return;
      const t=reduced?1:Math.min(1,(now-start)/duration);
      draw(1-Math.pow(1-t,3));
      if(t<1)motionRAF=requestAnimationFrame(frame);
      else {motionBusy=false;updateBuildCue();}
    }
    motionRAF=requestAnimationFrame(frame);
  }
  function updateBuildCue(){
    const steps=builds[current];
    $('build-counter').textContent=steps.length>1?String(beat+1).padStart(2,'0')+' / '+String(steps.length).padStart(2,'0'):'';
    $('build-label').textContent=steps.length>1?steps[beat]:'→ Next slide';
    $('build-cue').classList.toggle('running',motionBusy||cnnAutoActive);
    $('next').disabled=motionBusy||(current===slides.length-1&&beat===steps.length-1);
    $('previous').disabled=current===0&&beat===0;
    $('next').setAttribute('aria-busy',String(motionBusy));
    $('next').title=beat<steps.length-1?'Next animation: '+steps[beat+1]:'Next slide';
    $('previous').title=beat>0?'Rewind this animation':'Previous slide';
    slides[current].dataset.beat=String(beat);
    slides[current].dataset.beats=String(steps.length);
  }
  function markUnits(selector, stages){
    [...slides[current].querySelectorAll(selector)].forEach((element,i)=>{
      const stage=Array.isArray(stages)?stages[i]:stages;
      if(stage==null)return;
      const future=beat<stage;
      element.classList.add('build-unit');
      element.classList.toggle('build-future',future);
      element.classList.toggle('build-focus',beat===stage);
      element.setAttribute('aria-hidden',String(future));
      element.inert=future;
    });
  }
  function applyBuildVisibility(){
    switch(current){
      case 1:markUnits('.problem-output',1);break;
      case 2:markUnits('.journey article',[0,1,2,3,4]);break;
      case 3:
        slides[current].querySelectorAll('.route-thumb').forEach(e=>{const n={train:0,validation:1,test:2}[e.dataset.split];e.classList.add('build-unit');e.classList.toggle('build-future',beat<n);e.setAttribute('aria-hidden',String(beat<n));});
        markUnits('.split-legend>span',[0,1,2]);break;
      case 4:markUnits('.preprocess>figure',[0,1]);markUnits('.preprocess>.flow-arrow',[1,2]);markUnits('.tensor-demo',2);break;
      case 5:
        slides[current].querySelectorAll('.network-node').forEach((e,i)=>{e.classList.toggle('network-future',i>beat);e.classList.toggle('network-past',i<beat);});break;
      case 6:markUnits('.activation-column',[1,2,3]);break;
      case 7:markUnits('.prediction-line',[0,1,2,3,4]);break;
      case 8:markUnits('#tree-path',1);markUnits('#tree-path-detail',1);markUnits('.forest-votes>.mono',5);markUnits('#forest-votes',5);markUnits('.forest-votes>span.small',6);markUnits('#forest-mean',6);markUnits('#forest-leaf',4);break;
      case 10:markUnits('.improvement',2);break;
      case 11:markUnits('.score-row',[0,0,1,2,3,4]);break;
      case 12:markUnits('.error-comparison',1);markUnits('.error-share',2);markUnits('.error-layout>div>.big',2);markUnits('.error-layout>div>p',2);markUnits('.error-stat',2);break;
      case 13:markUnits('.closed-outcome',2);markUnits('.closed-route>p',2);markUnits('.score-pair',2);break;
      case 14:markUnits('.city-heading>p:last-child',2);break;
      case 15:markUnits('.route-row>.arch-input',0);markUnits('.route-row>.arch-model',1);markUnits('.route-row>.arch-result',2);markUnits('.route-row>.flow-arrow',[1,2]);markUnits('.traffic-row>.arch-input',3);markUnits('.traffic-row>.arch-model',4);markUnits('.traffic-row>.arch-result',5);markUnits('.traffic-row>.flow-arrow',[4,5]);break;
      case 16:markUnits('.route-demo-output',1);break;
      case 17:markUnits('.traffic-history',1);markUnits('.traffic-output>div',[0,2,3,4]);break;
      case 18:markUnits('.case-mark:not(.fail)',1);markUnits('.case-mark.fail',2);markUnits('.generalization-footer',2);break;
      case 19:markUnits('.training-charts>div',[1,2]);markUnits('.latest-results',3);break;
      case 20:markUnits('.failure-layout>aside',2);break;
      case 21:markUnits('.conclusion-columns>article',[0,1]);break;
      case 22:markUnits('.milestone-list>div',[0,1,2]);break;
      case 23:markUnits('.histogram-summary>div',[1,2]);markUnits('.histogram-summary>p',2);break;
    }
    updateBuildCue();
  }
  function prepareBuild(){
    if(current===5){layerIndex=beat;cnnProgress=1;}
    if(current===8){forestDepth=Math.min(3,beat);forestVotesProgress=beat>=5?1:0;}
    if(current===9)lstmStep=beat;
    if(current===10)augmentFlip=beat>=1;
    if(current===13)closedAnimation=beat===0?0:1;
    if(current===16&&beat===3)routeIndex=D.route_frames.length-1;
    if(current===19){lossProgress=beat>=1?1:0;missedProgress=beat>=2?1:0;}
    if(current===14){const v=$('city-success-video');if(Number.isFinite(v.duration))v.currentTime=beat===2?Math.max(0,v.duration-.15):0;}
    if(current===20){const v=$('failure-video');if(Number.isFinite(v.duration))v.currentTime=beat===2?Math.max(0,v.duration-.15):beat===1?Math.max(0,v.duration-12):0;}
  }
  function buildMotion(previousBeat){
    if(current===5){
      cnnProgress=0;drawClassicCNN();panClassicCNN();
      motion(beat>=1&&beat<=3?2300:1600,t=>{cnnProgress=t;drawClassicCNN();});
    }else if(current===7&&beat===5){replayIndex=0;renderReplay();toggleReplay();}
    else if(current===8&&beat===5){forestVotesProgress=0;motion(1100,t=>{forestVotesProgress=t;drawForestVotes();});}
    else if(current===13&&beat===1){motion(2400,t=>{closedAnimation=t;renderClosed();});}
    else if(current===14){
      const v=$('city-success-video');if(beat===1){v.currentTime=0;v.play().catch(()=>{});}else if(beat===2&&Number.isFinite(v.duration)){v.currentTime=Math.max(0,v.duration-.15);}
    }else if(current===16&&beat===2){routeIndex=0;renderRoute();toggleRoute();}
    else if(current===17&&beat===5){trafficIndex=0;renderTraffic();applyBuildVisibility();trafficTimer=setInterval(()=>{trafficIndex=(trafficIndex+1)%D.traffic.length;renderTraffic();applyBuildVisibility();},650);}
    else if(current===19&&beat===1){motion(1200,t=>{lossProgress=t;renderTraining();});}
    else if(current===19&&beat===2){motion(1200,t=>{missedProgress=t;renderTraining();});}
    else if(current===20){const v=$('failure-video');if(beat===1){if(Number.isFinite(v.duration))v.currentTime=Math.max(0,v.duration-12);v.play().catch(()=>{});}else if(beat===2&&Number.isFinite(v.duration)){v.currentTime=Math.max(0,v.duration-.15);}}
    else motion(current===17&&beat===1?1100:900,()=>{});
  }
  function setBuild(index,animate=true){
    const previous=beat;stopMotion();beat=Math.max(0,Math.min(builds[current].length-1,index));
    prepareBuild();renderCurrent();applyBuildVisibility();
    if(animate)buildMotion(previous);
    requestAnimationFrame(focusBuild);
  }
  function focusBuild(){
    const s=slides[current];
    if(innerWidth>700||s.scrollHeight<=s.clientHeight+3)return;
    let target;
    if(current===5)target=s.querySelector('.cnn-theater');
    else if(current===9)target=s.querySelector(beat===4?'.memory-output':'.memory-layout');
    else target=[...s.querySelectorAll('.build-focus:not(.build-future)')].at(-1);
    if(!target)return;
    const r=target.getBoundingClientRect(),area=s.getBoundingClientRect();
    if(r.top<area.top+75||r.bottom>area.bottom-85){
      const offset=s.scrollTop+r.top-area.top-95;
      s.scrollTo({top:Math.max(0,Math.min(s.scrollHeight-s.clientHeight,offset)),behavior:reduced?'instant':'smooth'});
    }
  }
  function advance(direction,skip=false){
    if(cnnAutoActive)stopMotion();
    if(skip){show(current+direction);return;}
    if(direction>0){if(motionBusy)return;if(beat<builds[current].length-1)setBuild(beat+1);else if(current<slides.length-1)show(current+1);}
    else if(beat>0)setBuild(beat-1,false);
    else if(current>0)show(current-1,true,true);
  }

  function canvas(id) {
    const element = typeof id === 'string' ? $(id) : id;
    const rect = element.getBoundingClientRect();
    const width = Math.max(1,rect.width), height = Math.max(1,rect.height);
    const scale = Math.min(devicePixelRatio || 1,2);
    element.width = Math.round(width*scale); element.height = Math.round(height*scale);
    const ctx = element.getContext('2d'); ctx.setTransform(scale,0,0,scale,0,0);
    return {element,ctx,w:width,h:height};
  }
  function wheel(id, value, color=C.lime) {
    const {ctx,w,h}=canvas(id), x=w/2,y=h/2,r=Math.min(w,h)*.39;
    ctx.strokeStyle=C.line;ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.stroke();
    ctx.save();ctx.translate(x,y);ctx.rotate(Math.max(-1,Math.min(1,value))*Math.PI*.85);
    ctx.strokeStyle=color;ctx.lineWidth=3;ctx.beginPath();ctx.arc(0,0,r*.82,Math.PI*1.12,Math.PI*1.88);ctx.stroke();
    ctx.beginPath();ctx.moveTo(-r,0);ctx.lineTo(-r*.18,-r*.1);ctx.lineTo(r*.18,-r*.1);ctx.lineTo(r,0);ctx.moveTo(0,0);ctx.lineTo(0,r);ctx.stroke();
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(0,0,5,0,Math.PI*2);ctx.fill();ctx.restore();
  }
  function heatmap(target, map, index=0) {
    const element=typeof target==='string'?$(target):target;
    const bytes=Uint8Array.from(atob(map.maps[index]),c=>c.charCodeAt(0));
    element.width=map.w;element.height=map.h;
    const ctx=element.getContext('2d'), image=ctx.createImageData(map.w,map.h);
    for(let i=0;i<bytes.length;i++){
      const t=bytes[i]/255;
      image.data[i*4]=Math.round(10+t*193);image.data[i*4+1]=Math.round(19+t*236);
      image.data[i*4+2]=Math.round(16+t*84);image.data[i*4+3]=255;
    }ctx.putImageData(image,0,0);
  }
  function pathTransform(paths,w,h,pad=20){
    const all=paths.flat();const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
    const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const scale=Math.min((w-2*pad)/Math.max(maxX-minX,1),(h-2*pad)/Math.max(maxY-minY,1));
    return p=>[(p[0]-(minX+maxX)/2)*scale+w/2,h/2-(p[1]-(minY+maxY)/2)*scale];
  }
  function drawPath(ctx,points,transform,color,width=2,progress=1){
    const count=Math.max(1,Math.ceil(points.length*progress));ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineCap='round';ctx.lineJoin='round';ctx.beginPath();
    points.slice(0,count).forEach((p,i)=>{const [x,y]=transform(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
    const [x,y]=transform(points[count-1]);ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();
  }
  function show(index, updateHash=true, landAtEnd=false){
    stopMotion();
    current=Math.max(0,Math.min(slides.length-1,index));
    beat=landAtEnd?builds[current].length-1:0;
    if(current===7)replayIndex=0;
    if(current===16)routeIndex=0;
    if(current===17)trafficIndex=0;
    prepareBuild();
    slides.forEach((s,i)=>{s.classList.toggle('active',i===current);s.setAttribute('aria-hidden',String(i!==current));if(i===current)s.scrollTop=0;});
    $('slide-number').textContent=String(current+1).padStart(2,'0')+' / '+slides.length;
    $('slide-title').textContent=slides[current].dataset.title;
    $('chapter').textContent=slides[current].dataset.chapter;
    $('deck-progress').style.width=((current+1)/slides.length*100)+'%';
    $('previous').disabled=current===0;$('next').disabled=current===slides.length-1;
    $('notes-text').textContent=notes[current];
    if(updateHash)history.replaceState(null,'','#'+(current+1));
    $$('#overview-list button').forEach((b,i)=>b.classList.toggle('current',i===current));
    $$('video').forEach(video=>{
      if(!video.closest('.slide').classList.contains('active'))video.pause();
      else if(video.hasAttribute('data-autoplay')&&!reduced)video.play().catch(()=>{});
    });
    stopReplay();stopRoute();
    requestAnimationFrame(()=>{renderCurrent();applyBuildVisibility();});
    document.title='NeuroDrive · '+slides[current].dataset.title;
  }
  function renderCurrent(){
    switch(current){
      case 1:renderProblem();break;
      case 3:renderRouteThumbs();break;
      case 4:renderPreprocess();break;
      case 5:renderNetwork();break;
      case 6:renderActivations();break;
      case 7:renderReplay();break;
      case 8:renderForest();break;
      case 9:renderLSTM();break;
      case 10:renderAugmentation();break;
      case 11:renderScores();break;
      case 12:renderError();break;
      case 13:renderClosed();break;
      case 16:renderRoute();break;
      case 17:renderTraffic();break;
      case 19:renderTraining();break;
      case 23:renderHistogram();break;
    }
    applyBuildVisibility();
  }
  function renderProblem(){
    const e=D.examples[2];$('problem-image').src=e.image;
    $('problem-value').textContent=signed(e.predictions.cnn_augmented);
    wheel('problem-wheel',e.predictions.cnn_augmented);
  }
  function initRoutes(){
    $('route-grid').innerHTML=D.routes.map((r,i)=>`<article class="route-thumb" data-split="${r.split}" title="${r.name}: ${r.split}, ${r.frames} frames"><img src="${r.image}" alt="Recorded ${r.split} route ${r.name}"><canvas class="route-path" id="thumb-path-${i}" aria-label="Recorded expert path"></canvas><div class="route-caption"><span>${r.name.toUpperCase()}</span><span>${r.frames}</span></div></article>`).join('');
  }
  function renderRouteThumbs(){D.routes.forEach((r,i)=>{const {ctx,w,h}=canvas('thumb-path-'+i);drawPath(ctx,r.path,pathTransform([r.path],w,h,5),r.split==='train'?C.lime:r.split==='test'?C.amber:C.cyan,1);});}
  function renderPreprocess(){
    const e=D.examples[preIndex];$('pre-raw').src=e.image;$('pre-crop').src=e.processed;
    $('pixel-grid').innerHTML=e.pixels.flat().map(v=>`<span title="Normalized value ${fmt(v)}" style="background:rgb(${Math.round((v+.5)*203)},${Math.round((v+.5)*255)},${Math.round((v+.5)*100)})"></span>`).join('');
  }
  const layers=[
    ['RGB input','3 × 48 × 96','The processed road image enters as three color channels. Speed and navigation join after visual encoding.'],
    ['Convolution 1','16 × 22 × 46','Sixteen learned 5 × 5 filters, stride 2, followed by ELU. The scanning grid shows one input channel of one learned filter.'],
    ['Convolution 2','24 × 10 × 22','Twenty-four learned 3 × 3 filters, stride 2, followed by ELU. The scanning grid shows one filter channel.'],
    ['Convolution 3','32 × 4 × 10','Thirty-two learned 3 × 3 filters, stride 2, followed by ELU. The scanning grid shows one filter channel.'],
    ['Pool + encode','32 × 2 × 4 → 64','Adaptive average pooling produces 256 values. A dense layer and ELU learn a 64-value visual representation.'],
    ['Fuse context','64 + 4 → 32','Concatenate speed / 30 and three navigation values. A dense layer with ELU maps the 68 inputs into 32 values.'],
    ['Steering output','32 → 1','The final linear layer produces one scaled steering value. Divide by five and clip to [−1, +1] for the reported command.']
  ];
  function initNetwork(){
    $('cnn-network').innerHTML='<div class="cnn-panorama"><canvas id="classic-cnn" role="img" aria-label="CNN forward pass with scanning convolution filters, stacked feature maps, a flattened vector, fully connected neurons and steering output"></canvas></div>';
  }
  function renderNetwork(){
    const e=D.examples[exampleIndex];
    $$('[data-cnn]').forEach(b=>{const selected=b.dataset.cnn===cnnKind;b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));});
    $('layer-number').textContent=String(layerIndex+1).padStart(2,'0');$('layer-title').textContent=layers[layerIndex][0]+(layerIndex===6?'  '+signed(e.predictions[cnnKind]):'');$('layer-detail').textContent=layers[layerIndex][2];
    drawClassicCNN();panClassicCNN();
  }
  function cnnImage(src){
    if(!cnnPictures.has(src)){const image=new Image();image.onload=()=>{if(current===5)drawClassicCNN();};image.src=src;cnnPictures.set(src,image);}
    return cnnPictures.get(src);
  }
  function cnnMap(layer,channel){
    const key=[exampleIndex,cnnKind,layer,channel].join(':');
    if(!cnnMaps.has(key)){const map=document.createElement('canvas');heatmap(map,D.examples[exampleIndex].activations[cnnKind][layer],channel);cnnMaps.set(key,map);}
    return cnnMaps.get(key);
  }
  function panClassicCNN(){
    const theater=$('cnn-network'),surface=theater.firstElementChild;
    const centers=[80,180,330,470,700,900,1050];
    const position=centers[layerIndex]/1160*surface.clientWidth;
    const desired=Math.max(0,Math.min(theater.scrollWidth-theater.clientWidth,position-theater.clientWidth/2));
    if(Math.abs(theater.scrollLeft-desired)>3)theater.scrollTo({left:desired,behavior:reduced?'instant':'smooth'});
  }
  function drawClassicCNN(){
    if(current!==5)return;
    const e=D.examples[exampleIndex],spec=D.cnn_diagram;if(!spec)return;
    const weights=spec.models[cnnKind],vectors=e.vectors[cnnKind];
    const {ctx,w,h}=canvas('classic-cnn');ctx.scale(w/1160,h/340);
    const y=142,phase=layerIndex,p=cnnProgress;
    const shapes=[{x:90,w:138,h:122},{x:258,w:111,h:112},{x:410,w:93,h:92},{x:545,w:76,h:74},{x:643,w:54,h:42}];
    function label(x,text,sub){ctx.textAlign='center';ctx.font='14px Arial';ctx.fillStyle=C.fg;ctx.fillText(text,x,263);if(sub){ctx.font='12px monospace';ctx.fillStyle=C.muted;ctx.fillText(sub,x,283);}}
    function point(s,u,v,depth=0){return [s.x-s.w/2+depth*6+u*s.w-v*s.h*.12,y-s.h/2-depth*4+v*s.h+u*s.w*.055];}
    function face(s,image,depth,active,reveal=1){
      const [x0,y0]=point(s,0,0,depth);ctx.save();ctx.translate(x0,y0);ctx.transform(1,.055,-.12,1,0,0);
      ctx.fillStyle=active?'#101c15':'#0b110f';ctx.fillRect(0,0,s.w,s.h);
      if(image&&((image instanceof HTMLCanvasElement)||image.complete)){
        ctx.save();ctx.beginPath();ctx.rect(0,0,s.w,s.h*reveal);ctx.clip();ctx.globalAlpha=active?.93:.36;ctx.drawImage(image,0,0,s.w,s.h);ctx.restore();
      }
      ctx.strokeStyle=active?C.lime:'#35483b';ctx.lineWidth=active?1.5:1;ctx.strokeRect(0,0,s.w,s.h);
      if(active){ctx.strokeStyle='#cbff6417';ctx.lineWidth=.5;for(let i=1;i<8;i++){ctx.beginPath();ctx.moveTo(i*s.w/8,0);ctx.lineTo(i*s.w/8,s.h);ctx.stroke();}}
      ctx.restore();
    }
    // Dense layers show selected real neurons and sampled checkpoint weights.
    const pooled=spec.pooled_ids.map(i=>[718,48+i/255*186]);
    const encoded=spec.encoded_ids.map((i,j)=>[820,46+j*27]);
    const hidden=spec.hidden_ids.map((i,j)=>[968,46+j*27]);
    const aux=(e.diagram_aux||[e.speed/30,1,0,0]).map((v,j)=>[808+j*39,296]);
    function connections(from,to,values,stage){
      const max=Math.max(.00001,...values.flat().map(Math.abs));
      for(let a=0;a<to.length;a++)for(let b=0;b<from.length;b++){
        const weight=values[a][b],strength=Math.abs(weight)/max,visible=phase>=stage;
        ctx.globalAlpha=visible?.06+strength*.30:.065;ctx.strokeStyle=visible?(weight>=0?C.lime:C.cyan):C.muted;ctx.lineWidth=.5+strength*.8;
        ctx.beginPath();ctx.moveTo(...from[b]);ctx.lineTo(...to[a]);ctx.stroke();
        if(phase===stage&&p<1&&!reduced&&(a+b)%5===0){const t=(p*2.4-a*.08-b*.05)%1;if(t>=0){ctx.globalAlpha=.9;ctx.fillStyle=weight>=0?C.lime:C.cyan;ctx.beginPath();ctx.arc(from[b][0]+(to[a][0]-from[b][0])*t,from[b][1]+(to[a][1]-from[b][1])*t,2.2,0,Math.PI*2);ctx.fill();}}
      }ctx.globalAlpha=1;
    }
    connections(pooled,encoded,weights.encode_weights,4);
    connections(encoded,hidden,weights.fuse_weights,5);
    connections(aux,hidden,weights.aux_weights,5);
    connections(hidden,[[1092,y]],[weights.output_weights],6);
    // The convolutional trunk retains the recognisable spatial tensor volumes.
    for(let i=0;i<4;i++){
      const s=shapes[i],active=phase>=i;
      if(i===0){for(let d=2;d>=0;d--)face(s,d===0?cnnImage(e.processed):null,d,active);}
      else for(let d=3;d>=0;d--){const map=cnnMap(i-1,[0,2,5,7][d]);face(s,map,d,active,phase===i?p:phase>i?1:.2);}
    }
    // Pooling is a real channel from the exact 32 × 2 × 4 pooled tensor.
    const ps=shapes[4];for(let d=2;d>=0;d--)face(ps,null,d,phase>=4);
    const pool=vectors.pooled||[],maxPool=Math.max(.001,...pool.map(Math.abs));
    ctx.save();const [px,py]=point(ps,0,0);ctx.translate(px,py);ctx.transform(1,.055,-.12,1,0,0);
    for(let i=0;i<8;i++){const v=pool[i]||0;ctx.globalAlpha=phase>=4?.18+.8*Math.abs(v)/maxPool:.12;ctx.fillStyle=v>=0?C.lime:C.cyan;ctx.fillRect((i%4)*ps.w/4+1,Math.floor(i/4)*ps.h/2+1,ps.w/4-2,ps.h/2-2);}ctx.restore();ctx.globalAlpha=1;
    for(let i=0;i<256;i++){const v=pool[i]||0;ctx.fillStyle=phase>=4?(v>=0?C.lime:C.cyan):'#243128';ctx.globalAlpha=phase>=4?.17+.83*Math.abs(v)/maxPool:.6;ctx.fillRect(712,48+i/256*186,12,Math.max(.8,186/256));}ctx.globalAlpha=1;
    function neurons(points,values,ids,stage){const max=Math.max(.001,...values.map(Math.abs));points.forEach(([x,yy],i)=>{const v=values[ids[i]],active=phase>=stage;ctx.beginPath();ctx.arc(x,yy,8,0,Math.PI*2);ctx.fillStyle=active?(v>=0?'#243b16':'#153139'):'#0c1510';ctx.fill();ctx.strokeStyle=active?(v>=0?C.lime:C.cyan):'#385044';ctx.lineWidth=active?1.5:1;ctx.stroke();if(active){ctx.globalAlpha=.25+.75*Math.abs(v)/max;ctx.beginPath();ctx.arc(x,yy,5,0,Math.PI*2);ctx.fillStyle=v>=0?C.lime:C.cyan;ctx.fill();ctx.globalAlpha=1;ctx.fillStyle=C.muted;ctx.textAlign='left';ctx.font='10px monospace';ctx.fillText(signed(v,2),x+13,yy+3);}});}
    neurons(encoded,vectors.encoded,spec.encoded_ids,4);neurons(hidden,vectors.hidden,spec.hidden_ids,5);
    aux.forEach(([x,yy],i)=>{const value=(e.diagram_aux||[e.speed/30,1,0,0])[i];ctx.fillStyle=phase>=5?(value?C.cyan:'#24383c'):'#17211d';ctx.beginPath();ctx.arc(x,yy,4,0,Math.PI*2);ctx.fill();ctx.font='10px monospace';ctx.textAlign='center';ctx.fillStyle=C.muted;ctx.fillText(['speed','F','L','R'][i],x,314);});
    // A travelling receptive field illustrates spatial convolution; it does not refit weights.
    if(phase>=1&&phase<=3){
      const source=shapes[phase-1],kernel=weights.kernels[phase-1],size=kernel.length;
      const dims=[[96,48,46,22],[46,22,22,10],[22,10,10,4]][phase-1];
      const index=Math.min(dims[2]*dims[3]-1,Math.floor(p*dims[2]*dims[3]));
      const col=index%dims[2],row=Math.floor(index/dims[2]),u=col*2/dims[0],v=row*2/dims[1];
      const corners=[[u,v],[u+size/dims[0],v],[u+size/dims[0],v+size/dims[1]],[u,v+size/dims[1]]].map(([a,b])=>point(source,a,b));
      ctx.save();ctx.shadowBlur=14;ctx.shadowColor=C.amber;ctx.strokeStyle=C.amber;ctx.lineWidth=2;ctx.beginPath();corners.forEach(([x,yy],i)=>i?ctx.lineTo(x,yy):ctx.moveTo(x,yy));ctx.closePath();ctx.stroke();ctx.restore();
      const kx=source.x-22,ky=22,cell=44/size,maxK=Math.max(...kernel.flat().map(Math.abs),.0001);
      kernel.forEach((r,a)=>r.forEach((value,b)=>{ctx.fillStyle=value>=0?C.lime:C.cyan;ctx.globalAlpha=.15+.85*Math.abs(value)/maxK;ctx.fillRect(kx+b*cell,ky+a*cell,cell-1,cell-1);}));ctx.globalAlpha=1;
      ctx.strokeStyle='#ffb57266';ctx.lineWidth=.8;ctx.beginPath();ctx.moveTo(kx+22,ky+46);ctx.lineTo(corners[0][0],corners[0][1]);ctx.stroke();
      ctx.fillStyle=C.amber;ctx.textAlign='center';ctx.font='11px monospace';ctx.fillText(size+'×'+size+' kernel',source.x,13);
    }
    // Flat structural links join the spatial trunk to the flattened representation.
    for(let i=0;i<4;i++){const a=shapes[i],b=shapes[i+1];ctx.strokeStyle=phase>i?'#87a16a':'#26332a';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(a.x+a.w/2+16,y);ctx.lineTo(b.x-b.w/2-5,y);ctx.stroke();}
    ctx.strokeStyle=phase>=4?C.lime:'#26332a';ctx.beginPath();ctx.moveTo(680,y);ctx.lineTo(710,y);ctx.stroke();
    const outActive=phase>=6;ctx.save();ctx.shadowColor=C.lime;ctx.shadowBlur=outActive?25:0;ctx.beginPath();ctx.arc(1092,y,22,0,Math.PI*2);ctx.fillStyle=outActive?'#243817':'#0b130d';ctx.fill();ctx.strokeStyle=outActive?C.lime:'#3a4c3d';ctx.lineWidth=2;ctx.stroke();ctx.restore();
    ctx.textAlign='center';ctx.fillStyle=outActive?C.lime:C.muted;ctx.font='30px Arial';ctx.fillText(outActive?signed(e.predictions[cnnKind]):'?',1092,201);ctx.fillStyle=C.muted;ctx.font='11px monospace';ctx.fillText('÷ 5, clip',1092,225);
    label(90,'RGB input','3 × 48 × 96');label(258,'Convolution 1','16 × 22 × 46');label(410,'Convolution 2','24 × 10 × 22');label(545,'Convolution 3','32 × 4 × 10');
    label(643,'Avg pool','32 × 2 × 4');label(718,'Flatten','256');label(820,'Dense 64','8 units shown');label(968,'Dense 32','8 units shown');label(1092,'Steering','1 output');
    ctx.fillStyle=C.muted;ctx.font='10px monospace';ctx.textAlign='left';ctx.fillText('ELU after each convolution',206,310);ctx.fillText('Speed + navigation join here',764,333);
    ctx.textAlign='right';ctx.fillStyle=C.lime;ctx.fillText('+ weight',1040,15);ctx.fillStyle=C.cyan;ctx.fillText('− weight',1142,15);
    $('classic-cnn').setAttribute('aria-label','CNN stage '+(phase+1)+' of 7: '+layers[phase][0]+'. '+(outActive?'Actual steering '+signed(e.predictions[cnnKind]):'Arrow advances the signal through the network.'));
  }
  function playClassicCNN(){
    if(cnnAutoActive){stopMotion();updateBuildCue();return;}
    stopMotion();beat=0;prepareBuild();renderCurrent();cnnAutoActive=true;$('cnn-play').textContent='Ⅱ Pause animation';
    const durations=[900,2300,2300,2300,1800,1700,1700],start=performance.now(),total=durations.reduce((a,b)=>a+b,0);
    function frame(now){
      if(!cnnAutoActive||current!==5)return;
      const elapsed=now-start;let offset=0,index=0;
      while(index<6&&elapsed>=offset+durations[index]){offset+=durations[index];index++;}
      if(beat!==index){beat=index;layerIndex=index;renderNetwork();applyBuildVisibility();panClassicCNN();}
      cnnProgress=reduced?1:Math.min(1,(elapsed-offset)/durations[index]);drawClassicCNN();updateBuildCue();
      if(elapsed<total)cnnAutoRAF=requestAnimationFrame(frame);
      else{cnnAutoActive=false;cnnProgress=1;drawClassicCNN();$('cnn-play').textContent='↻ Replay full forward pass';updateBuildCue();}
    }
    cnnAutoRAF=requestAnimationFrame(frame);
  }
  function renderActivations(){
    const e=D.examples[exampleIndex];$('activation-input').src=e.image;$('activation-prediction').textContent='Steering '+signed(e.predictions[cnnKind]);
    $('activation-model-label').textContent=modelNames[cnnKind]+' checkpoint';
    $('activation-model').textContent=cnnKind==='cnn_augmented'?'Compare baseline activations':'Compare augmented activations';
    $('activation-columns').innerHTML=[0,1,2].map((i)=>`<div class="activation-column"><h3>Convolution ${i+1}</h3><p>${[16,24,32][i]} learned channels · ELU response</p><div class="feature-grid">${Array.from({length:8},(_,j)=>`<canvas id="activation-${i}-${j}" aria-label="Layer ${i+1}, channel ${j+1}"></canvas>`).join('')}</div></div>`).join('');
    for(let i=0;i<3;i++)for(let j=0;j<8;j++)heatmap('activation-'+i+'-'+j,e.activations[cnnKind][i],j);
  }
  const replayRoutes=[...new Set(D.replay.map(r=>r.episode))];
  let replayRows=D.replay.filter(r=>r.episode===replayRoutes[0]);
  function initReplay(){
    $('replay-route-select').innerHTML=replayRoutes.map(r=>`<option value="${r}">${r.replace('research-v2-','').toUpperCase()}</option>`).join('');
    $('replay-scrub').max=replayRows.length-1;
    $('prediction-dials').innerHTML=['target','random_forest','cnn_baseline','cnn_augmented','cnn_lstm'].map(key=>`<div class="prediction-line"><span>${key==='target'?'Expert command':modelNames[key]}</span><div class="prediction-track"><i id="marker-${key}" class="${key==='target'?'reference':''}"></i></div><strong id="value-${key}"></strong></div>`).join('');
  }
  function renderReplay(){
    const r=replayRows[replayIndex];$('replay-image').src=r.image;
    $('replay-route').textContent=r.episode.replace('research-v2-','').toUpperCase()+' / '+fmt(r.speed,1)+' km/h';
    $('replay-time').textContent=fmt(r.step*.1,1)+' s';$('replay-index').textContent=(replayIndex+1)+' / '+replayRows.length;
    $('replay-scrub').value=replayIndex;
    for(const key of ['target','random_forest','cnn_baseline','cnn_augmented','cnn_lstm']){
      const value=key==='target'?r.target:r.predictions[key];$('value-'+key).textContent=signed(value);
      $('marker-'+key).style.left=(Math.max(0,Math.min(1,(value+1)/2))*100)+'%';
      if(key==='cnn_augmented')$('value-'+key).style.color=C.lime;
    }
  }
  function stopReplay(){if(replayTimer)clearInterval(replayTimer);replayTimer=null;$('replay-play').textContent='▶ Play';}
  function toggleReplay(){if(replayTimer){stopReplay();return;}$('replay-play').textContent='Ⅱ Pause';replayTimer=setInterval(()=>{replayIndex=(replayIndex+1)%replayRows.length;renderReplay();},300);}
  function renderForest(){
    const e=D.examples[forestIndex];$('forest-input').src=e.image;
    const path=e.tree_path;
    const nodes=e.tree_preview;
    const xy=n=>[600/(2**n.depth)*(n.slot+.5),40+n.depth*100];
    let svg='<svg viewBox="0 0 600 300" role="img" aria-label="Actual first three levels of the saved decision tree, with selected path in lime">';
    for(const n of nodes.filter(n=>n.depth<2)){
      const [x,y]=xy(n);
      for(const [child,left] of [[n.left,true],[n.right,false]]){
        const target=nodes.find(p=>p.node===child);if(!target)continue;
        const [tx,ty]=xy(target),chosen=n.selected&&target.selected&&target.depth<forestDepth;
        svg+=`<path d="M${x},${y+27} L${tx},${ty-27}" stroke="${chosen?C.lime:C.line}" stroke-width="${chosen?2:1}" fill="none"/>`;
        if(chosen&&target.depth===forestDepth-1&&!reduced)svg+=`<circle r="3" fill="${C.lime}"><animateMotion dur="0.75s" repeatCount="1" fill="freeze" path="M${x},${y+27} L${tx},${ty-27}"/></circle>`;
        svg+=`<text x="${(x+tx)/2+(left?-10:10)}" y="${(y+ty)/2}" fill="${chosen?C.lime:C.muted}" text-anchor="middle" font-family="monospace" font-size="12">${left?'≤':'>'}</text>`;
      }
    }
    for(const n of nodes){
      const [x,y]=xy(n),name=n.feature.replace('Vertical gradient · row ','Vertical Δ r').replace('Horizontal gradient · row ','Horizontal Δ r').replace(' mean · row ',' mean r').replace(' col ',' c');
      const chosen=n.selected&&n.depth<forestDepth;
      svg+=`<g opacity="${n.depth<forestDepth?1:.2}" data-depth="${n.depth}"><title>${n.feature}: ${n.left<0?'prediction '+fmt(n.value,6):'observation '+fmt(n.value,6)+', threshold '+fmt(n.threshold,6)}</title><rect x="${x-70}" y="${y-27}" width="140" height="54" rx="2" fill="#090d0b" stroke="${chosen?'#718c4c':C.line}"/><text x="${x}" y="${y-5}" text-anchor="middle" font-size="10" font-family="monospace" fill="${chosen?C.fg:C.muted}">${name}</text><text x="${x}" y="${y+15}" text-anchor="middle" font-size="12" font-family="monospace" fill="${chosen?C.lime:C.muted}">${n.left<0?signed(n.value,5):'≤ '+fmt(n.threshold,5)}</text></g>`;
    }
    $('tree-path').innerHTML=svg+'</svg>';
    if(beat>=1&&beat<=3){const decision=path[beat-1];$('tree-path-detail').textContent=decision.feature+': '+fmt(decision.value,5)+(decision.left?' ≤ ':' > ')+fmt(decision.threshold,5)+' · '+(decision.left?'left':'right')+' branch';}
    else $('tree-path-detail').textContent=(path.length-3)+' further decisions on the selected path · actual leaf '+signed(e.tree_leaf);
    drawForestVotes();
    $('forest-mean').textContent=signed(e.predictions.random_forest);
    $('forest-leaf').textContent='Tree 1: '+signed(e.tree_leaf)+' · Expert: '+signed(e.target);
  }
  function drawForestVotes(){
    const e=D.examples[forestIndex];
    const {ctx,w,h}=canvas('forest-votes');const votes=e.tree_votes,min=Math.min(-.08,...votes),max=Math.max(.08,...votes),x=v=>15+(v-min)/(max-min)*(w-30);
    ctx.strokeStyle=C.line;ctx.beginPath();ctx.moveTo(15,h-25);ctx.lineTo(w-15,h-25);ctx.stroke();
    votes.slice(0,Math.round(votes.length*forestVotesProgress)).forEach((v,i)=>{ctx.fillStyle='#a8b09f';ctx.globalAlpha=.65;ctx.fillRect(x(v)-1,10+(i%5)*12,2,9);});ctx.globalAlpha=1;
    if(beat>=6){ctx.strokeStyle=C.lime;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x(e.predictions.random_forest),4);ctx.lineTo(x(e.predictions.random_forest),h-22);ctx.stroke();}
    ctx.fillStyle=C.muted;ctx.font='11px monospace';ctx.textAlign='left';ctx.fillText(signed(min,2),10,h-5);ctx.textAlign='right';ctx.fillText(signed(max,2),w-10,h-5);
  }
  function renderLSTM(){
    const e=D.examples[lstmExample],state=e.memory[lstmStep];
    $('lstm-frames').innerHTML=e.history.map((src,i)=>`<figure class="lstm-frame ${i===lstmStep?'active':i<lstmStep?'visited':''}"><img src="${src}" alt="Actual LSTM input ${fmt((i-4)*.1,1)} seconds"><p>${i===4?'Now':fmt((i-4)*.1,1)+' s'} ${i===lstmStep?' / processing':''}</p></figure>`).join('');
    $('lstm-time').textContent='STEP '+(lstmStep+1)+' / 5';
    $('hidden-grid').innerHTML=state.hidden.map((v,i)=>{
      const a=Math.min(1,Math.abs(v));const rgb=v>=0?[203,255,100]:[112,222,236];
      return `<span style="background:rgba(${rgb.join(',')},${.08+a*.92})" title="Unit ${i+1}: ${fmt(v,4)}"></span>`;
    }).join('');
    $('memory-gates').innerHTML=[['Input',state.input_gate],['Forget',state.forget_gate],['Output',state.output_gate]].map(([name,values])=>`<div class="gate-line"><span>${name}</span><div class="gate-track"><span style="width:${mean(values)*100}%"></span></div><span>${fmt(mean(values),2)}</span></div>`).join('');
    $('lstm-output').textContent=lstmStep===4?signed(e.predictions.cnn_lstm):'…';
    $('lstm-step').innerHTML=lstmStep===4?'Restart sequence <span>↻</span>':'Next frame <span>→</span>';
  }
  function renderAugmentation(){
    const e=D.augmentation;$('augment-image').src=e.image;
    $('augment-image').parentElement.classList.toggle('flipped',augmentFlip);
    $('augment-target').textContent=signed(e.target*(augmentFlip?-1:1));
    $('augment-label').textContent=augmentFlip?'REFLECTED TRAINING EXAMPLE':'ORIGINAL TRAINING EXAMPLE';
    $('augment-toggle').innerHTML=(augmentFlip?'Restore original':'Reflect image and label')+' <span>↔</span>';
  }
  function renderScores(){
    const scores=D.metrics.scores.test;
    const order=['always_straight','train_mean','random_forest','cnn_baseline','cnn_lstm','cnn_augmented'];
    const max=Math.max(...order.map(k=>scores[k][selectedMetric]))*1.05;
    $('score-bars').innerHTML=order.map(key=>`<div class="score-row ${key==='cnn_augmented'?'selected':''}"><span class="score-name">${modelNames[key]}</span><div class="bar-track"><span style="width:${scores[key][selectedMetric]/max*100}%"></span></div><span class="score-value">${fmt(scores[key][selectedMetric],5)}</span></div>`).join('');
    $('metric-description').textContent={route_macro_mae:'Route-macro MAE averages the mean absolute error of each route with equal weight.',turn_mae:'Turning MAE considers expert commands with |steering| ≥ 0.05. All methods share the same endpoints.',rmse:'RMSE gives large prediction errors more weight. Rare saturated expert commands dominate squared error.'}[selectedMetric];
    $$('[data-metric]').forEach(b=>{const selected=b.dataset.metric===selectedMetric;b.classList.toggle('selected',selected);b.setAttribute('aria-pressed',String(selected));});
  }
  function renderError(){
    const e=D.examples.at(-1);$('error-image').src=e.image;$('error-caption').textContent=e.episode.replace('research-v2-','').toUpperCase()+' · observation '+e.step+' · largest selected-model absolute error';
    $('error-target').textContent=signed(e.target);$('error-pred').textContent=signed(e.predictions.cnn_augmented);
  }
  function initClosed(){
    $('closed-routes').innerHTML=['CSC','SCC','SC'].map(map=>{
      const cnn=D.closed.runs.find(r=>r.map===map&&r.model==='cnn_augmented');
      return `<article class="closed-route"><h3>${map} / seed ${cnn.seed}</h3><canvas id="closed-path-${map}" aria-label="Logged CNN and always-straight paths on ${map}"></canvas><div class="closed-outcome"><span style="color:${cnn.arrived?C.lime:C.amber}">CNN ${cnn.arrived?'arrived':'off road'}</span><span class="muted">Zero: off road</span></div><p>${fmt(cnn.final_route_completion*100,1)}% native CNN progress<br>${fmt(cnn.simulation_seconds,1)} simulated seconds</p></article>`;
    }).join('');
  }
  function renderClosed(){
    ['CSC','SCC','SC'].forEach(map=>{
      const runs=D.closed.runs.filter(r=>r.map===map),cnn=runs.find(r=>r.model==='cnn_augmented'),zero=runs.find(r=>r.model==='always_straight');
      const {ctx,w,h}=canvas('closed-path-'+map);const transform=pathTransform(runs.map(r=>r.path),w,h,23);
      drawPath(ctx,cnn.path,transform,'#1b2918',12,1);
      drawPath(ctx,zero.path,transform,'#7d8583',2,closedAnimation);
      drawPath(ctx,cnn.path,transform,cnn.arrived?C.lime:C.amber,2.5,closedAnimation);
      const [x,y]=transform(cnn.path[0]);ctx.fillStyle=C.muted;ctx.font='10px monospace';ctx.fillText('start',x+8,y+13);
    });
  }
  function animateClosed(){
    cancelAnimationFrame(closedRAF);closedStart=performance.now();
    function frame(now){closedAnimation=reduced?1:Math.min(1,(now-closedStart)/3500);renderClosed();if(closedAnimation<1&&current===13)closedRAF=requestAnimationFrame(frame);}
    closedRAF=requestAnimationFrame(frame);
  }
  function renderRoute(){
    const r=D.route_frames[routeIndex],points=Array.from({length:5},(_,i)=>[r.points[i*2],r.points[i*2+1]]);
    const {ctx,w,h}=canvas('route-points'),pad=35;
    const maxSide=Math.max(10,...points.map(p=>Math.abs(p[1]))),scaleX=(w-2*pad)/(maxSide*2),scaleY=(h-2*pad)/22;
    const transform=p=>[w/2-p[1]*scaleX,h-pad-p[0]*scaleY];
    ctx.strokeStyle=C.line;ctx.lineWidth=1;ctx.setLineDash([3,6]);ctx.beginPath();ctx.moveTo(w/2,pad);ctx.lineTo(w/2,h-pad);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=C.muted;ctx.font='11px monospace';ctx.textAlign='left';ctx.fillText('ego-relative lane points',8,14);
    const path=[[0,0],...points];drawPath(ctx,path,transform,C.lime,2.5);
    points.forEach((p,i)=>{const [x,y]=transform(p);ctx.fillStyle=C.fg;ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();ctx.fillStyle=C.muted;ctx.fillText([3,5,8,12,20][i]+' m',x+11,y+4);});
    const [x,y]=transform([0,0]);ctx.fillStyle=C.cyan;ctx.beginPath();ctx.moveTo(x,y-10);ctx.lineTo(x-7,y+6);ctx.lineTo(x+7,y+6);ctx.closePath();ctx.fill();
    ctx.fillStyle=C.muted;ctx.fillText('ego',x+14,y+5);
    $('route-steer').textContent=signed(r.steering);$('route-detail').textContent=r.command.toUpperCase()+' instruction · same frozen route CNN';
    $('route-time').textContent=fmt(r.time,1)+' s';$('route-scrub').value=routeIndex;wheel('route-wheel',r.steering);
  }
  function stopRoute(){if(routeTimer)clearInterval(routeTimer);routeTimer=null;$('route-play').textContent='▶ Play';}
  function toggleRoute(){if(routeTimer){stopRoute();return;}$('route-play').textContent='Ⅱ Pause';routeTimer=setInterval(()=>{routeIndex=(routeIndex+1)%D.route_frames.length;renderRoute();},100);}
  function renderTraffic(){
    const r=D.traffic[trafficIndex];$('traffic-views').innerHTML=r.images.map((src,i)=>`<figure class="traffic-view"><img src="${src}" alt="Actual recorded ${['front','left','right'][i]} camera input"><span>${['FRONT','LEFT +60°','RIGHT −60°'][i]}</span></figure>`).join('');
    $('traffic-speed').textContent=fmt(r.speed,1);$('traffic-target').textContent=fmt(r.target,1);
    $('traffic-stop').textContent=(r.stop_probability*100<.1?'<0.1':fmt(r.stop_probability*100,1))+'%';
    $('traffic-throttle').textContent=signed(r.throttle,2);$('traffic-throttle').style.color=r.throttle<0?C.amber:C.fg;
    $('traffic-context').textContent=fmt(r.time,1)+' s / '+r.command.toUpperCase();$('traffic-scrub').value=trafficIndex;
  }
  function initGeneralization(){
    const aliases={'baseline-market':'Market / 1062','baseline-opened-final-v2-1':'City 71 / 3051','baseline-opened-final-v2-2':'City 72 / 3052','baseline-opened-final-v1-2':'City 62 / 2052','baseline-canal':'Canal / 1061','baseline-opened-final-v2-3':'City 73 / 3053','baseline-opened-final-v1-3':'City 63 / 2053','baseline-junction':'Junction / 1063','baseline-opened-final-v1-1':'City 61 / 2051','regression-meridian-known30':'Known route / 30'};
    $('generalization-grid').innerHTML=D.development7.map((r,i)=>`<article class="case-mark ${r.passed?'':'fail'}"><strong class="case-num">${r.passed?'✓':'×'}</strong><p>${aliases[r.name]||r.name.replace('baseline-meridian-traffic-','Meridian / ')}</p><span>${r.passed?'ARRIVED':'COLLISION'} · ${fmt(r.time,1)} s</span></article>`).join('');
  }
  function lineChart(id,values,color,options={}){
    const {ctx,w,h}=canvas(id),left=40,right=17,top=15,bottom=30;
    const min=options.min??0,max=options.max??Math.max(...values)*1.12;
    const x=i=>left+i/(values.length-1)*(w-left-right),y=v=>h-bottom-(v-min)/(max-min)*(h-top-bottom);
    ctx.font='11px monospace';ctx.textAlign='right';
    for(let i=0;i<4;i++){const v=min+(max-min)*i/3,yy=y(v);ctx.strokeStyle=C.line;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(w-right,yy);ctx.stroke();ctx.fillStyle=C.muted;ctx.fillText(options.percent?Math.round(v*100)+'%':fmt(v,2),left-10,yy+4);}
    ctx.fillStyle=C.muted;ctx.textAlign='center';values.forEach((v,i)=>ctx.fillText(String(i+1),x(i),h-7));
    const progress=options.progress??1,count=Math.max(1,Math.ceil(values.length*progress));
    ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.beginPath();values.slice(0,count).forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));ctx.stroke();
    values.slice(0,count).forEach((v,i)=>{ctx.fillStyle=color;ctx.beginPath();ctx.arc(x(i),y(v),4,0,Math.PI*2);ctx.fill();});
    if(progress>=1){ctx.fillStyle=C.fg;ctx.textAlign='right';ctx.fillText(options.percent?fmt(values.at(-1)*100,1)+'%':fmt(values.at(-1),3),w-right,y(values.at(-1))-13);}
  }
  function renderTraining(){lineChart('train-loss',D.latest_history.map(r=>r.loss),C.lime,{min:0,max:.48,progress:lossProgress});lineChart('stop-loss',D.latest_history.map(r=>r.missed_stop_rate),C.amber,{min:0,max:.5,percent:true,progress:missedProgress});}
  function renderHistogram(){
    const {ctx,w,h}=canvas('steering-histogram'),left=52,right=20,top=22,bottom=35;
    const bins=D.histogram,max=Math.max(...bins)*1.1,bw=(w-left-right)/bins.length;
    ctx.font='11px monospace';ctx.textAlign='right';
    for(let i=0;i<4;i++){const value=Math.round(max*i/3),y=h-bottom-value/max*(h-top-bottom);ctx.strokeStyle=C.line;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(w-right,y);ctx.stroke();ctx.fillStyle=C.muted;ctx.fillText(value.toLocaleString(),left-9,y+4);}
    bins.forEach((v,i)=>{const x=left+i*bw,y=h-bottom-v/max*(h-top-bottom);ctx.fillStyle=i===19||i===20?C.lime:'#738568';ctx.fillRect(x+1,y,bw-2,h-bottom-y);});
    ctx.textAlign='center';[-1,-.5,0,.5,1].forEach(v=>{ctx.fillStyle=C.muted;ctx.fillText(String(v),left+(v+1)/2*(w-left-right),h-10);});
    ctx.textAlign='left';ctx.fillStyle=C.muted;ctx.fillText('recorded frames',left,12);
    const total=Object.values(D.dataset_summary).reduce((s,r)=>s+r.frames,0),turn=Object.values(D.dataset_summary).reduce((s,r)=>s+r.turning_frames,0);
    $('straight-share').textContent=fmt((total-turn)/total*100,1)+'%';$('turn-share').textContent=fmt(turn/total*100,1)+'%';
  }
  function initAttempts(){
    const attempts=D.attempts;
    $('attempt-count').textContent=attempts.length+' saved development summaries.\nSelect a checkpoint to inspect its outcome.';
    $('attempt-grid').innerHTML=attempts.map((a,i)=>`<button data-attempt="${i}" title="${a.name}"><span>${a.name.replace(/^dual-/,'')}</span><i style="background:${a.passed?C.lime:C.amber}"></i></button>`).join('');
    function selected(i){const a=attempts[i];$$('[data-attempt]').forEach((b,j)=>{b.classList.toggle('selected',i===j);b.setAttribute('aria-pressed',String(i===j));});
      $('attempt-detail').innerHTML=`<span class="mono small muted">SELECTED SNAPSHOT</span><h3>${a.name.replace(/^dual-/,'')}</h3><strong class="huge ${a.passed?'lime':'amber'}">${a.arrivals}<small> / ${a.expected??'?'}</small></strong><p>Recorded arrivals / then-required cases</p><div class="attempt-facts"><p>${a.recorded} recorded cases</p><p>Latest recorded outcome: ${a.last||'not specified'}</p><p>${a.passed?'Development suite passed at that stage. Final qualification is separate.':'Development did not pass. Unattempted cases are not counted as measured failures.'}</p></div>`;
    }
    $$('[data-attempt]').forEach(b=>b.addEventListener('click',()=>selected(+b.dataset.attempt)));
    selected(Math.max(0,attempts.findIndex(a=>a.name==='dual-allpixel12-epoch6')));
  }

  $('next').addEventListener('click',()=>advance(1));$('previous').addEventListener('click',()=>advance(-1));
  $('overview-open').addEventListener('click',()=>$('overview').showModal());$('overview-close').addEventListener('click',()=>$('overview').close());
  $('overview').addEventListener('click',e=>{if(e.target===$('overview'))$('overview').close();});
  $('overview-list').innerHTML=slides.map((s,i)=>`<button data-slide="${i}"><span>${String(i+1).padStart(2,'0')}</span>${s.dataset.title}</button>`).join('');
  $$('#overview-list button').forEach(b=>b.addEventListener('click',()=>{show(+b.dataset.slide);$('overview').close();}));
  $('notes-toggle').addEventListener('click',()=>{$('notes').hidden=!$('notes').hidden;});
  $('fullscreen').addEventListener('click',()=>{if(document.fullscreenElement)document.exitFullscreen?.().catch(()=>{});else document.documentElement.requestFullscreen?.().catch(()=>{});});
  document.addEventListener('keydown',event=>{
    if($('overview').open||event.ctrlKey||event.metaKey||event.altKey)return;
    if(['INPUT','SELECT','TEXTAREA','VIDEO'].includes(event.target.tagName))return;
    if(event.key===' '&&['BUTTON','A'].includes(event.target.tagName))return;
    if(['ArrowRight','PageDown',' '].includes(event.key)){event.preventDefault();if(!event.repeat)advance(1,event.shiftKey);}
    else if(['ArrowLeft','PageUp'].includes(event.key)){event.preventDefault();if(!event.repeat)advance(-1,event.shiftKey);}
    else if(event.key==='Home')show(0);else if(event.key==='End')show(slides.length-1);
    else if(event.key.toLowerCase()==='n')$('notes-toggle').click();
    else if(event.key.toLowerCase()==='f')$('fullscreen').click();
    else if(event.key.toLowerCase()==='o')$('overview-open').click();
    else if(event.key==='Escape')$('notes').hidden=true;
  });
  window.addEventListener('hashchange',()=>{const n=parseInt(location.hash.slice(1),10);if(Number.isFinite(n))show(n-1,false);});
  let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(renderCurrent,120);});
  document.addEventListener('visibilitychange',()=>{if(document.hidden){stopMotion();$$('video').forEach(v=>v.pause());updateBuildCue();}});
  $('pre-next').addEventListener('click',()=>{preIndex=(preIndex+1)%D.examples.length;renderPreprocess();});
  $('layer-next').addEventListener('click',()=>{if(!motionBusy)setBuild((beat+1)%layers.length);});
  $('cnn-play').addEventListener('click',playClassicCNN);
  $$('[data-cnn]').forEach(b=>b.addEventListener('click',()=>{cnnKind=b.dataset.cnn;$$('[data-cnn]').forEach(x=>{x.classList.toggle('selected',x===b);x.setAttribute('aria-pressed',String(x===b));});renderNetwork();}));
  $('activation-next').addEventListener('click',()=>{exampleIndex=(exampleIndex+1)%D.examples.length;renderActivations();applyBuildVisibility();});
  $('activation-model').addEventListener('click',()=>{cnnKind=cnnKind==='cnn_augmented'?'cnn_baseline':'cnn_augmented';renderActivations();applyBuildVisibility();});
  $('replay-play').addEventListener('click',()=>{if(replayTimer)stopReplay();else if(beat!==5)setBuild(5);else toggleReplay();});
  $('replay-scrub').addEventListener('input',e=>{replayIndex=+e.target.value;renderReplay();});
  $('replay-route-select').addEventListener('change',e=>{stopReplay();replayRows=D.replay.filter(r=>r.episode===e.target.value);replayIndex=0;$('replay-scrub').max=replayRows.length-1;renderReplay();});
  $('forest-next').addEventListener('click',()=>{forestIndex=(forestIndex+1)%D.examples.length;setBuild(0,false);});
  $('lstm-step').addEventListener('click',()=>{if(!motionBusy)setBuild((beat+1)%5);});
  $('lstm-next').addEventListener('click',()=>{lstmExample=(lstmExample+1)%D.examples.length;setBuild(0,false);});
  $('augment-toggle').addEventListener('click',()=>setBuild(augmentFlip?0:1));
  $$('[data-metric]').forEach(b=>b.addEventListener('click',()=>{selectedMetric=b.dataset.metric;renderScores();applyBuildVisibility();}));
  $('closed-animate').addEventListener('click',()=>setBuild(1));
  $('route-scrub').max=D.route_frames.length-1;$('route-scrub').addEventListener('input',e=>{routeIndex=+e.target.value;renderRoute();});$('route-play').addEventListener('click',()=>{if(routeTimer)stopRoute();else if(beat!==2)setBuild(2);else toggleRoute();});
  $('traffic-scrub').max=D.traffic.length-1;$('traffic-scrub').addEventListener('input',e=>{trafficIndex=+e.target.value;renderTraffic();});
  $('traffic-next').addEventListener('click',()=>{trafficIndex=(trafficIndex+1)%D.traffic.length;renderTraffic();applyBuildVisibility();});
  $('failure-jump').addEventListener('click',()=>setBuild(1));
  $('city-play').addEventListener('click',()=>{const v=$('city-success-video');if(v.paused){if(beat!==1)setBuild(1);else v.play().catch(()=>{});}else v.pause();});
  $('city-success-video').addEventListener('play',()=>{$('city-play').textContent='Ⅱ Pause recording';});
  $('city-success-video').addEventListener('pause',()=>{$('city-play').textContent='▶ Play recorded drive';});
  initRoutes();initNetwork();initReplay();initClosed();initGeneralization();initAttempts();
  show((parseInt(location.hash.slice(1),10)||1)-1,false);
  window.neurodriveDeck={slideCount:slides.length,show,index:()=>current,verification:D.inference_verification};
})();
