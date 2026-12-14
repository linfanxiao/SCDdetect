// Run after prepare_illustrator_panels.py. Creates native editable AI and PDF.
var base=File($.fileName).parent;
function readJSON(f){f.open('r');var x=eval('('+f.read()+')');f.close();return x;}
function trace(s){var f=new File(base+'/assembly_log.txt');f.open('a');f.writeln(s);f.close();}
var plans=readJSON(new File(base+'/assembly_plan.json'));
var selected=new File(base+'/selection.json');var only=selected.exists?readJSON(selected).figure:0;
var dest=base.parent;var aiDir=new Folder(dest+'/AI');aiDir.create();var pdfDir=new Folder(dest+'/PDF');pdfDir.create();
var previous=app.userInteractionLevel;app.userInteractionLevel=UserInteractionLevel.DONTDISPLAYALERTS;
var result=[];
try{
 for(var k=0;k<plans.length;k++){
  var plan=plans[k];if(only&&only!==plan.number)continue;
  var target=app.documents.add(DocumentColorSpace.RGB,plan.width,plan.height);
  target.artboards[0].artboardRect=[0,plan.height,plan.width,0];
  var scale=Math.min(plan.width/plan.source_width,plan.height/plan.source_height);
  var mx=(plan.width-plan.source_width*scale)/2;var my=(plan.height-plan.source_height*scale)/2;
  for(var j=0;j<plan.parts.length;j++){
   var part=plan.parts[j];trace('eFigure '+plan.number+' '+part.name);
   var source=app.open(new File(base+'/'+part.file));trace('Opened '+source.name);
   for(var ti=0;ti<source.textFrames.length;ti++){
    var t=source.textFrames[ti];if(!t.contents.length)continue;
    t.textRange.characterAttributes.textFont=app.textFonts.getByName('ArialMT');
    var genes=/BCL11A|ETAA1|DCHS2|HBS1L|EML1|NOS2|PLRG1|ALDH8A1/g;var m;
    while((m=genes.exec(t.contents))!==null)for(var ci=m.index;ci<m.index+m[0].length;ci++)t.characters[ci].characterAttributes.textFont=app.textFonts.getByName('Arial-ItalicMT');
   }
   var group=source.groupItems.add();var items=[];
   for(var i=0;i<source.pageItems.length;i++){var p=source.pageItems[i];if(p!==group&&p.parent.typename==='Layer')items.push(p);}
   for(var i=0;i<items.length;i++)items[i].move(group,ElementPlacement.PLACEATEND);
   trace('Grouped');var left=group.left;var top=group.top;var sourceTop=source.artboards[0].artboardRect[1];
   var placed=group.duplicate(target.layers[0],ElementPlacement.PLACEATEND);placed.name=part.name;
   placed.resize(scale*100,scale*100,true,true,true,true,scale*100,Transformation.TOPLEFT);
   placed.position=[mx+left*scale,plan.height-my-(sourceTop-top)*scale];
   source.close(SaveOptions.DONOTSAVECHANGES);
  }
  app.activeDocument=target;
  for(var fi=0;fi<target.textFrames.length;fi++){
   var tf=target.textFrames[fi],st=tf.contents;
   if(/^[A-I]$/.test(st)&&tf.textRange.characterAttributes.size>=9){tf.textRange.characterAttributes.size=10;tf.textRange.characterAttributes.textFont=app.textFonts.getByName('ArialMT');}
   var sr=/\bP\b|\bq\b/g,sm;while((sm=sr.exec(st))!==null)if(sm.index<tf.characters.length)tf.characters[sm.index].characterAttributes.textFont=app.textFonts.getByName('Arial-ItalicMT');
  }
  var aiOptions=new IllustratorSaveOptions();aiOptions.pdfCompatible=true;aiOptions.compressed=true;
  target.saveAs(new File(aiDir+'/Fig_S'+plan.number+'.ai'),aiOptions);
  var pdf=new PDFSaveOptions();pdf.preserveEditability=false;pdf.artboardRange='1';pdf.viewAfterSaving=false;
  target.saveAs(new File(pdfDir+'/Fig_S'+plan.number+'.pdf'),pdf);
  result.push('eFigure '+plan.number+': '+plan.parts.length+' vector panels, '+target.textFrames.length+' text objects, '+target.rasterItems.length+' raster objects');
  target.close(SaveOptions.DONOTSAVECHANGES);
 }
}catch(e){trace('ERROR '+e.toString()+' line '+e.line);try{source.close(SaveOptions.DONOTSAVECHANGES);}catch(ignore){}try{target.close(SaveOptions.DONOTSAVECHANGES);}catch(ignore){}throw e;}
finally{try{app.userInteractionLevel=previous;}catch(ignore){}}
result.join('\n');
