import hashlib, json
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

NUM = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
CAT = ['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod']
SCHEMA = NUM + CAT
SERVICES = ['PhoneService','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
EXTRA = ['charge_per_month','monthly_charge_x_tenure','tenure_years','num_services','charge_per_service']
SOURCE_SHA = '16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91'
SPLIT_SHA = '40ec4acb390c431498768541f692eb49c451595eb9d697652efe2abdb5a1f6b9'
DEFAULT = {'selection':'mi','scaler':'standard','encoding':'onehot','balancing':'none','threshold':0.5}

def expected_schema():
    return SCHEMA.copy()

def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def clean(frame):
    if not isinstance(frame,pd.DataFrame) or not frame.columns.is_unique or set(frame.columns)!=set(SCHEMA):
        raise ValueError('Expected unique exact source feature columns')
    d=frame.loc[:,SCHEMA].copy(deep=True)
    for col in NUM:
        s=d[col].astype('string').str.strip().replace('',pd.NA)
        try: d[col]=pd.to_numeric(s,errors='raise').astype(float)
        except (ValueError,TypeError) as exc: raise ValueError(f'Invalid numeric value in {col}') from exc
    for col in CAT:
        v=d[col].astype('string').str.strip().replace('',pd.NA); d[col]=v.astype(object).where(v.notna(),np.nan)
    return d

def feature_frame(frame):
    d=clean(frame); count=pd.Series(0.0,index=d.index); unknown=pd.Series(False,index=d.index)
    for col in SERVICES:
        s=d[col]; allowed={'DSL','Fiber optic','No'} if col=='InternetService' else {'Yes','No','No internet service','No phone service'}
        unknown |= s.isna() | ~s.isin(allowed)
        count += (s.isin(['DSL','Fiber optic']) if col=='InternetService' else s.eq('Yes')).astype(float)
    if unknown.any(): raise ValueError('Unknown or missing service value: inspect before counting')
    d['TotalCharges_missing']=d.TotalCharges.isna().astype(int)
    d['charge_per_month']=np.where(d.tenure.eq(0),0,d.TotalCharges/d.tenure)
    d.loc[d.TotalCharges.isna() | d.tenure.isna(),'charge_per_month']=np.nan
    d['monthly_charge_x_tenure']=d.MonthlyCharges*d.tenure
    d['tenure_years']=d.tenure/12
    d['num_services']=count
    d['charge_per_service']=np.where(count.eq(0),0,d.MonthlyCharges/count)
    d.loc[d.MonthlyCharges.isna() | count.isna(),'charge_per_service']=np.nan
    return d

class Features(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): self.fit_ids_=tuple(X.index); return self
    def transform(self,X): return feature_frame(X)

def _preprocessor(config):
    scaler=StandardScaler() if config['scaler']=='standard' else MinMaxScaler()
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False) if config['encoding']=='onehot' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)
    return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',scaler)]),NUM+EXTRA),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),('encode',encoder)]),CAT)],verbose_feature_names_out=False)

def _candidates(X):
    n=len(NUM+EXTRA); corr=pd.DataFrame(X[:,:n]).corr().abs(); removed=set()
    for i in range(n):
        for j in range(i+1,n):
            if corr.iloc[i,j]>.85 and i not in removed and j not in removed: removed.add(j)
    return np.array([i for i in range(X.shape[1]) if i not in removed])

class Selector(BaseEstimator,TransformerMixin):
    def __init__(self,method='mi'): self.method=method
    def fit(self,X,y):
        self.n_fit_=len(X)
        if self.method=='all': self.indices_=np.arange(X.shape[1]); return self
        if self.method=='mi':
            discrete=np.array([i in (0,7) or i>=len(NUM+EXTRA) for i in range(X.shape[1])])
            candidates=_candidates(X); values=X[:,candidates].copy(); mask=discrete[candidates]
            for j in np.flatnonzero(mask): values[:,j]=pd.factorize(values[:,j],sort=True)[0]
            scores=mutual_info_classif(values,y,discrete_features=mask,random_state=42)
            self.scores_=scores; self.indices_=candidates[np.argsort(-scores,kind='stable')[:12]]
        elif self.method=='rfe':
            candidates=_candidates(X); model=RFE(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1),n_features_to_select=max(1,len(candidates)//2),step=1).fit(X[:,candidates],y)
            self.indices_=candidates[np.flatnonzero(model.support_)]
        else: raise ValueError('Unknown selection')
        return self
    def transform(self,X): return X[:,self.indices_]

def _profile(config=None):
    c=DEFAULT.copy(); c.update(config or {})
    if set(c)!=set(DEFAULT) or c['selection'] not in ('all','mi','rfe') or c['scaler'] not in ('standard','minmax') or c['encoding'] not in ('onehot','ordinal') or c['balancing'] not in ('none','ros','smote','class_weight') or c['threshold'] not in (0.3,0.4,0.5): raise ValueError('Invalid profile')
    return c

def make_steps(config=None):
    c=_profile(config)
    steps=[('features',Features()),('prep',_preprocessor(c)),('select',Selector(c['selection']))]
    if c['balancing'] in ('ros','smote'):
        try: from imblearn.over_sampling import RandomOverSampler, SMOTE
        except ImportError as exc: raise ImportError('Install imbalanced-learn: %pip install imbalanced-learn; restart runtime and rerun.') from exc
        steps.append(('sample',(RandomOverSampler if c['balancing']=='ros' else SMOTE)(random_state=42)))
    steps.append(('model',LogisticRegression(max_iter=1000,random_state=42,class_weight='balanced' if c['balancing']=='class_weight' else None)))
    return steps

def pipeline_type(config=None):
    c=_profile(config)
    if c['balancing'] in ('ros','smote'):
        try: from imblearn.pipeline import Pipeline as SamplingPipeline
        except ImportError as exc: raise ImportError('Install imbalanced-learn: %pip install imbalanced-learn; restart runtime and rerun.') from exc
        return SamplingPipeline
    return Pipeline

def make_chain(config=None):
    c=_profile(config)
    if c['balancing'] in ('ros','smote'):
        try: from imblearn.pipeline import Pipeline as SamplingPipeline
        except ImportError as exc: raise ImportError('Install imbalanced-learn: %pip install imbalanced-learn; restart runtime and rerun.') from exc
        return SamplingPipeline(make_steps(c))
    return Pipeline(make_steps(c))

def verify_builder(fn):
    for c in [None,{'balancing':'ros'}]:
        actual=fn(c); expected=make_chain(c)
        if type(actual)!=type(expected) or list(actual.named_steps)!=list(expected.named_steps): raise AssertionError('Pipeline type or step names differ')
        if repr(actual.get_params(deep=True))!=repr(expected.get_params(deep=True)): raise AssertionError('Pipeline settings differ')
        if any(k.endswith('_') and not k.startswith('__') for k in vars(actual)): raise AssertionError('Pipeline must be unfitted')
    return True

def load_lab(data_dir='.'):
    path=Path(data_dir); source=path/'telco_source.csv'; split=path/'M3_Split_Card.json'
    if _sha(source)!=SOURCE_SHA or _sha(split)!=SPLIT_SHA: raise ValueError('Source or split card differs from the frozen course files')
    ids=json.loads(split.read_text(encoding='utf8'))['ids']; groups=[set(ids[k]) for k in ('train','validation','final_test')]
    raw=pd.read_csv(source,dtype={'TotalCharges':'string'}).set_index('customerID')
    if [len(x) for x in groups]!=[4225,1409,1409] or any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))) or set.union(*groups)!=set(raw.index): raise ValueError('Invalid split')
    a=raw.loc[ids['train']]; b=raw.loc[ids['validation']]
    state={'train_X':a[SCHEMA].copy(), 'train_y':a.Churn.copy(), 'validation_X':b[SCHEMA].copy(), 'validation_y':b.Churn.copy(), 'test_ids':frozenset(ids['final_test'])}
    state['development_X']=pd.concat([state['train_X'],state['validation_X']]); state['development_y']=pd.concat([state['train_y'],state['validation_y']]); state['results']={}
    return state

def _metrics(y,p):
    return {'correct':int(np.sum(np.asarray(y)==np.asarray(p))),'N':len(y),'tp':int(np.sum((np.asarray(y)=='Yes') & (np.asarray(p)=='Yes'))),'fp':int(np.sum((np.asarray(y)=='No') & (np.asarray(p)=='Yes'))),'fn':int(np.sum((np.asarray(y)=='Yes') & (np.asarray(p)=='No'))),'accuracy':accuracy_score(y,p),'precision':precision_score(y,p,pos_label='Yes',zero_division=0),'recall':recall_score(y,p,pos_label='Yes',zero_division=0),'f1':f1_score(y,p,pos_label='Yes',zero_division=0)}
def _predict(model,X,threshold=.5):
    return np.where(model.predict_proba(X)[:,list(model.classes_).index('Yes')]>=threshold,'Yes','No')
def _fit(state,config=None,builder=None):
    m=(builder or make_chain)(config); m.fit(state['train_X'],state['train_y']); return m

def round1(state,make_chain=None):
    x=state['train_X']; cleaned=clean(x); f=feature_frame(x); imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(cleaned[NUM]); filled=pd.DataFrame(imputer.transform(cleaned[NUM]),columns=NUM,index=x.index)
    rows=[]
    three=['tenure','MonthlyCharges','TotalCharges']; cats=['Contract','PaymentMethod','InternetService']
    for label,scale in [('none','passthrough'),('standard',StandardScaler()),('minmax',MinMaxScaler())]:
        model=Pipeline([('features',Features()),('prep',ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',scale)]),three)])),('model',KNeighborsClassifier(n_neighbors=5))])
        model.fit(x,state['train_y']); rows.append({'comparison':'scaling_'+label,**_metrics(state['validation_y'],model.predict(state['validation_X']))})
    for label,encoder in [('ordinal',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]:
        model=Pipeline([('features',Features()),('prep',ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())]),three),('cat',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('encode',encoder)]),cats)])),('model',KNeighborsClassifier(n_neighbors=5))])
        model.fit(x,state['train_y']); rows.append({'comparison':'encoding_'+label,**_metrics(state['validation_y'],model.predict(state['validation_X']))})
    baseline=_fit(state,None,make_chain); rows.append({'comparison':'pipeline_logistic_baseline',**_metrics(state['validation_y'],_predict(baseline,state['validation_X']))})
    missing_ids=cleaned.index[cleaned.TotalCharges.isna()]; known_ids=cleaned.index[cleaned.TotalCharges.notna()][:4]; preview_ids=known_ids.append(missing_ids[:1])
    train_tenure=filled[['tenure']]; standard=StandardScaler().fit(train_tenure); minimum=MinMaxScaler().fit(train_tenure)
    scale_preview=pd.DataFrame({'tenure':train_tenure.iloc[:4,0].to_numpy(),'standard':standard.transform(train_tenure.iloc[:4]).ravel(),'minmax':minimum.transform(train_tenure.iloc[:4]).ravel(),'train_mean':standard.mean_[0],'train_std':standard.scale_[0],'train_min':minimum.data_min_[0],'train_max':minimum.data_max_[0]})
    train_contract=cleaned[['Contract']]; ordinal=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1).fit(train_contract); onehot=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(train_contract)
    examples=pd.DataFrame({'Contract':[str(ordinal.categories_[0][0]),'A synthetic unknown plan']}); encoded=onehot.transform(examples)
    encoding_preview=pd.DataFrame({'contract':examples.Contract,'ordinal':ordinal.transform(examples).ravel(),'onehot_columns':json.dumps(onehot.get_feature_names_out().tolist()),'onehot_values':[json.dumps(row.tolist()) for row in encoded]})
    result={'raw_preview':x.loc[preview_ids].copy(),'clean_preview':cleaned.loc[preview_ids],'missing':cleaned.isna().sum().rename('missing').to_frame(),'imputation':pd.DataFrame({'train_median':imputer.statistics_},index=NUM),'imputed_preview':filled.loc[preview_ids],'features_preview':f.loc[preview_ids,SERVICES+['TotalCharges_missing']+EXTRA],'scale_preview':scale_preview,'encoding_preview':encoding_preview,'comparisons':pd.DataFrame(rows)}
    state['results']['round1']=result; return result

def round2(state,make_chain=None):
    builder=make_chain or globals()['make_chain']; x=state['train_X']; y=state['train_y']; xv=state['validation_X']; yv=state['validation_y']
    # Feature-selection comparisons use RF100 as in the source lesson; fitted once on train.
    prep=Pipeline([('features',Features()),('prep',_preprocessor(_profile()))]); a=prep.fit_transform(x,y); b=prep.transform(xv); names=prep.named_steps['prep'].get_feature_names_out()
    corr=pd.DataFrame(a,columns=names).corr().abs(); pairs=[{'feature_a':names[i],'feature_b':names[j],'correlation':corr.iloc[i,j]} for i in range(len(NUM+EXTRA)) for j in range(i+1,len(NUM+EXTRA)) if corr.iloc[i,j]>.85]
    candidates=_candidates(a); mask=np.array([i in (0,7) or i>=len(NUM+EXTRA) for i in candidates]); values=a[:,candidates].copy()
    for j in np.flatnonzero(mask): values[:,j]=pd.factorize(values[:,j],sort=True)[0]
    scores=mutual_info_classif(values,y,discrete_features=mask,random_state=42); mi=candidates[np.argsort(-scores,kind='stable')[:12]]
    rfe=RFE(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1),n_features_to_select=len(candidates)//2,step=1).fit(a[:,candidates],y); rfe_indices=candidates[np.flatnonzero(rfe.support_)]; rf=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1).fit(a,y)
    selectrows=[]
    for label,idx in [('all',np.arange(a.shape[1])),('MI12',mi),('RFE_RF100',rfe_indices)]:
        m=RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=-1).fit(a[:,idx],y); selectrows.append({'selection':label,'n_features':len(idx),**_metrics(yv,m.predict(b[:,idx]))})
    rows=[]; fitted={}
    for label,c in [('baseline',{}),('ROS',{'balancing':'ros'}),('SMOTE',{'balancing':'smote'}),('class_weight',{'balancing':'class_weight'})]:
        m=_fit(state,c,builder); fitted[label]=m
        before=int((y=='Yes').sum()); n_before=len(y)
        if 'sample' in m.named_steps:
            transformed=m.named_steps['select'].transform(m.named_steps['prep'].transform(m.named_steps['features'].transform(x)))
            _,sample_y=clone(m.named_steps['sample']).fit_resample(transformed,y); n_after=len(sample_y); after=int((sample_y=='Yes').sum())
        else: n_after=n_before; after=before
        rows.append({'strategy':label,'threshold':.5,'train_rows_before':n_before,'train_rows_after':n_after,'train_yes_before':before,'train_yes_after':after,'retrained':True,**_metrics(yv,_predict(m,xv))})
    for t in (.3,.4,.5): rows.append({'strategy':'threshold_baseline','threshold':t,'train_rows_before':len(y),'train_rows_after':len(y),'train_yes_before':int((y=='Yes').sum()),'train_yes_after':int((y=='Yes').sum()),'retrained':False,**_metrics(yv,_predict(fitted['baseline'],xv,t))})
    cv=[]; dx=state['development_X']; dy=state['development_y']
    for name,split in [('KFold5',KFold(5,shuffle=True,random_state=42)),('Stratified5',StratifiedKFold(5,shuffle=True,random_state=42))]:
        for k,(tr,va) in enumerate(split.split(dx,dy),1):
            m=builder(None); m.fit(dx.iloc[tr],dy.iloc[tr]); cv.append({'strategy':name,'fold':k,'train_n':len(tr),'check_n':len(va),'train_yes_rate':float((dy.iloc[tr]=='Yes').mean()),'check_yes_rate':float((dy.iloc[va]=='Yes').mean()),**_metrics(dy.iloc[va],_predict(m,dx.iloc[va]))})
    cvdf=pd.DataFrame(cv); summary=cvdf.groupby('strategy')[['accuracy','precision','recall','f1']].agg(['mean',lambda s:s.std(ddof=0)]); summary.columns=['_'.join(c).replace('<lambda_0>','std') for c in summary.columns]; summary=summary.reset_index()
    summary=pd.concat([pd.DataFrame([{'strategy':'holdout',**{k+'_mean':v for k,v in _metrics(yv,_predict(fitted['baseline'],xv)).items() if k in ('accuracy','precision','recall','f1')}}]),summary],ignore_index=True)
    train=clean(x)[NUM]; valid=clean(xv)[NUM]; imp=SimpleImputer(strategy='median').fit(train); aa=imp.transform(train); bb=imp.transform(valid); leak=[]
    for label,fitdata in [('wrong_development',np.vstack([aa,bb])),('correct_train',aa)]:
        sc=StandardScaler().fit(fitdata); model=LogisticRegression(max_iter=1000,random_state=42).fit(sc.transform(aa),y); leak.append({'fit':label,'fit_rows':len(fitdata),'means':json.dumps(sc.mean_.tolist()),**_metrics(yv,model.predict(sc.transform(bb)))})
    score_by_name=dict(zip(names[candidates],scores)); importance_by_name=dict(zip(names,rf.feature_importances_))
    feature_evidence=pd.DataFrame([{'selection':label,'feature':names[i],'mi_score':score_by_name.get(names[i],np.nan),'full_RF_importance':importance_by_name[names[i]],'origin':'full-feature RF100, not RFE score'} for label,indices in [('MI12',mi),('RFE_RF100',rfe_indices)] for i in list(indices)[:4]])
    result={'selection_scores':pd.DataFrame(selectrows),'feature_evidence':feature_evidence,'selected_names':pd.DataFrame([{'selection':label,'feature':names[i]} for label,inds in [('all',range(len(names))),('MI12',mi),('RFE_RF100',rfe_indices)] for i in inds]),'correlation_pairs':pd.DataFrame(pairs,columns=['feature_a','feature_b','correlation']),'mi_scores':pd.DataFrame({'feature':names[candidates],'mi_score':scores}).sort_values('mi_score',ascending=False),'rf_importance':pd.DataFrame({'feature':names,'importance':rf.feature_importances_}).sort_values('importance',ascending=False),'strategies':pd.DataFrame(rows),'cv_folds':cvdf,'cv_summary':summary,'leakage':pd.DataFrame(leak)}
    state['results']['round2']=result; state['fitted']=fitted['baseline']; return result

def output(name,frame,text_only=True):
    print('\n'+str(name)); print(frame.to_string(index=True))
    if not text_only:
        try:
            from IPython.display import display, HTML
            display(HTML('<style>th, td {text-align: left !important;}</style>' + frame.to_html(index=True,justify='left')))
        except Exception: pass

def run_guard_tests(fn):
    example=pd.DataFrame([{c:('Yes' if c in CAT else 1) for c in SCHEMA}],index=['unusual_index']); original=example.copy(deep=True); shuffled=example[SCHEMA[::-1]].copy()
    got=fn(shuffled,expected_schema())
    if not isinstance(got,pd.DataFrame) or list(got.columns)!=SCHEMA or got is shuffled: raise AssertionError('Return a distinct reordered DataFrame')
    pd.testing.assert_frame_equal(got,example); pd.testing.assert_frame_equal(example,original)
    got.iloc[0,0]=999
    if shuffled.iloc[0,-1]==999: raise AssertionError('Return a deep copy')
    novel=example.copy(); novel['Contract']='new category'; pd.testing.assert_frame_equal(fn(novel,expected_schema()),novel)
    cases=[('missing_column',example.drop(columns='Contract'),expected_schema()),('extra_column',example.assign(extra=1),expected_schema()),('duplicate_column',pd.concat([example,example[['Contract']]],axis=1),expected_schema()),('not_dataframe','not a frame',expected_schema()),('duplicate_expected',example,SCHEMA+['Contract'])]
    for label,invalid,expected in cases:
        try: fn(invalid,expected)
        except ValueError: continue
        except Exception as exc: raise AssertionError(f'{label} must raise ValueError') from exc
        raise AssertionError(label+' must raise ValueError')
    return pd.DataFrame([{'test':name,'status':'PASS'} for name in ['reorder','deep_copy','input_unchanged','nondefault_index','unknown_category']+[c[0] for c in cases]])

def new_input_trial(state,guard):
    run_guard_tests(guard)
    if 'fitted' not in state: raise ValueError('Run round2 first')
    row={'SeniorCitizen':0,'tenure':12,'MonthlyCharges':65,'TotalCharges':'780','gender':'Female','Partner':'Yes','Dependents':'No','PhoneService':'Yes','MultipleLines':'No','InternetService':'DSL','OnlineSecurity':'Yes','OnlineBackup':'No','DeviceProtection':'No','TechSupport':'Yes','StreamingTV':'No','StreamingMovies':'No','Contract':'Month-to-month','PaperlessBilling':'Yes','PaymentMethod':'Electronic check'}
    a=pd.DataFrame([row])[SCHEMA]; b=a.copy(); b['Contract']='New plan'; out=[]
    model=state['fitted']; prep=model.named_steps['prep']; encoder=prep.named_transformers_['cat'].named_steps['encode']
    if not isinstance(encoder,OneHotEncoder): raise ValueError('This trial expects the default one-hot model')
    categorical_names=encoder.get_feature_names_out(CAT); contract_names=[n for n in categorical_names if n.startswith('Contract_')]
    all_names=prep.get_feature_names_out(); indices=[list(all_names).index(n) for n in contract_names]
    for name,frame in [('known',a),('new_category',b)]:
        before=frame.copy(deep=True); shuffled=frame[SCHEMA[::-1]].copy(deep=True); shuffled_before=shuffled.copy(deep=True)
        guarded=guard(shuffled,expected_schema())
        if guarded is shuffled or list(guarded.columns)!=SCHEMA: raise AssertionError('Guard must return a distinct ordered copy')
        pd.testing.assert_frame_equal(shuffled,shuffled_before); pd.testing.assert_frame_equal(frame,before)
        transformed=prep.transform(model.named_steps['features'].transform(guarded)); encoded=transformed[0,indices].tolist()
        out.append({'case':name,'prediction':_predict(model,guarded)[0],'encodedContract_columns':json.dumps(contract_names),'encodedContract_values':json.dumps(encoded),'unknown_policy':'ignore','guard_check':'reordered, distinct copy, input unchanged','rejection_reason':''})
    try: guard(a.drop(columns='Contract'),expected_schema())
    except ValueError as exc: out.append({'case':'missing_column','prediction':'rejected','rejection_reason':str(exc) or 'ValueError: expected columns differ'})
    else: raise AssertionError('Missing column accepted')
    return pd.DataFrame(out)

def export_lab(state,answers,chosen_profile,guard,output_dir='.'):
    run_guard_tests(guard)
    if 'round2' not in state['results']: raise ValueError('Run round2 first')
    if not isinstance(answers,(str,dict)) or not answers: raise ValueError('Provide your analysis')
    c=_profile(chosen_profile)
    if c!=DEFAULT: raise ValueError('The core export records the default measured profile; write your recommendation in answers.')
    path=Path(output_dir); path.mkdir(parents=True,exist_ok=True)
    tables=[]
    for group,items in state['results'].items():
        for name,frame in items.items():
            if name in ('raw_preview','clean_preview','imputed_preview','features_preview','scale_preview'): continue
            part=frame.copy().reset_index().astype(object); part.insert(0,'table',group+'.'+name); tables.append(part)
    combined=pd.concat(tables,ignore_index=True,sort=False); combined.to_csv(path/'M3C6_Results.csv',index=False)
    config={'result_signature':result_signature(state),'profile':c,'schema':SCHEMA,'source_sha256':SOURCE_SHA,'split_sha256':SPLIT_SHA,'test':'sealed','versions':{'numpy':version('numpy'),'pandas':version('pandas'),'sklearn':version('scikit-learn'),'imblearn':version('imbalanced-learn')}}
    (path/'M3C6_Config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2,sort_keys=True),encoding='utf8')
    analysis = '# M3C6 — My analysis\n\n' + (answers.strip() if isinstance(answers,str) else '\n\n'.join('## '+str(k)+'\n\n'+str(v) for k,v in answers.items())) + '\n'
    (path/'M3C6_Analysis.md').write_text(analysis,encoding='utf8')
    hashes={n:_sha(path/n) for n in ('M3C6_Results.csv','M3C6_Config.json','M3C6_Analysis.md')}; signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    manifest={'files':hashes,'signature':signature}; (path/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True),encoding='utf8')
    return manifest

def check_signature(output_dir='.'):
    path=Path(output_dir); manifest=json.loads((path/'manifest.json').read_text(encoding='utf8')); hashes={n:_sha(path/n) for n in manifest['files']}; return hashes==manifest['files'] and hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()==manifest['signature']


def result_signature(state):
    if 'round2' not in state['results']: raise ValueError('Run both rounds first')
    h=hashlib.sha256()
    for group in sorted(state['results']):
        for name in sorted(state['results'][group]):
            frame=state['results'][group][name]
            h.update((group+'.'+name).encode()); h.update(frame.to_csv(index=True,float_format='%.10g').encode('utf8'))
    return h.hexdigest()

def compare_repeat(state,reference_signature):
    if result_signature(state)!=reference_signature.strip(): raise AssertionError('Repeat signature differs; rerun and inspect your choices and data.')
    return pd.DataFrame([{'test':'repeat_signature','status':'PASS','signature':result_signature(state)}])
