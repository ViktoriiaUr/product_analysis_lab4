from __future__ import annotations
import ast, json, os, re
import numpy as np
import pandas as pd
from google import genai

class AIAnalyst:
    def __init__(self, api_key=None, model="gemini-2.5-flash", use_llm=True):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model
        self.use_llm = bool(use_llm and self.api_key and genai is not None)
        self.client = genai.Client(api_key=self.api_key) if self.use_llm else None

    def _ask_llm(self, system, payload):
        if not self.use_llm:
            return None
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=f"""
                {system}

                Дані для аналізу:
                {payload}
                """
            )
            return response.text
        except Exception as exc:
            return f"LLM_ERROR: {exc}"

    @staticmethod
    def load_data(folder="data"):
        names=["registrations","sessions","payments","activities","activities_aggregated","user_split_groups","country_info_dict","activity_type_dict","feature_type_dict"]
        tables={}
        for name in names:
            path=os.path.join(folder,name+'.csv')
            if os.path.exists(path):
                df=pd.read_csv(path)
                for c in df.columns:
                    if c.endswith('_dt') or c=='dt': 
                        df[c]=pd.to_datetime(df[c],errors='coerce')
                tables[name]=df
        return tables

    @staticmethod
    def _check(df):
        if not isinstance(df,pd.DataFrame): 
            raise TypeError('Очікується pandas DataFrame.')
        if df.empty: 
            raise ValueError('Таблиця порожня.')

    def auto_eda(self,df,name='dataset'):
        self._check(df)
        miss=pd.DataFrame({'missing':df.isna().sum(),'missing_pct':(df.isna().mean()*100).round(2)})
        num=df.select_dtypes(include=np.number)
        stats=num.describe(percentiles=[.01,.25,.5,.75,.99]).T.round(3)
        out={}
        for c in num:
            s=num[c].dropna()
            if len(s) and s.nunique()>1:
                q1,q3=s.quantile([.25,.75]); iqr=q3-q1
                k=int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum())
                out[c]={'iqr_outliers':k,'pct':round(k/len(s)*100,2)}
        cats={c:df[c].value_counts(dropna=False).head(10).to_dict() for c in df.select_dtypes(include=['object','category','bool'])}
        dates={c:{'min':str(df[c].min()),'max':str(df[c].max())} for c in df if pd.api.types.is_datetime64_any_dtype(df[c])}
        evidence={'dataset':name,'rows':len(df),'columns':len(df.columns),'dtypes':{c:str(t) for c,t in df.dtypes.items()},'missing':miss.to_dict('index'),'duplicates':int(df.duplicated().sum()),'numeric_stats':stats.to_dict('index'),'outliers':out,'categories':cats,'date_ranges':dates}
        interpretation=self._ask_llm('Ти досвідчений аналітик даних. Українською поясни якість датасету, спираючись ЛИШЕ на факти нижче. Не вигадуй чисел. Вкажи ризики та наступні кроки.',evidence)
        if not interpretation or interpretation.startswith('GEMINI_ERROR:'):
            interpretation=f"Локальний звіт: {len(df)} рядків, {len(df.columns)} колонок, пропусків {int(df.isna().sum().sum())}, дублікатів {int(df.duplicated().sum())}. Перевірте викиди та коректність типів перед подальшим аналізом."
        return {'evidence':evidence,'missing_table':miss,'numeric_summary':stats,'interpretation':interpretation}

    def _evidence(self,tables):
        r=tables['registrations']
        p=tables['payments']
        s=tables['sessions']
        pay=p.merge(r[['user_id','app','country_code']],on='user_id',how='left')
        return {'registered_users':int(r.user_id.nunique()),'paying_users':int(p.user_id.nunique()),'revenue_usd':round(float(p.amount_usd.sum()),2),'revenue_by_platform':pay.groupby('app').amount_usd.sum().round(2).to_dict(),'revenue_by_country_top10':pay.groupby('country_code').amount_usd.sum().nlargest(10).round(2).to_dict(),'users_by_platform':r.groupby('app').user_id.nunique().to_dict(),'session_duration':s.duration.describe().round(2).to_dict()}

    @staticmethod
    def _parse_hypotheses(text):
        if not text:
            return None
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", cleaned, flags=re.S)
            if not match:
                return None
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        if isinstance(data, dict):
            data = data.get("hypotheses", [])
        if not isinstance(data, list):
            return None
        result = []
        for item in data:
            if isinstance(item, str):
                result.append({"hypothesis": item, "numerical_basis": "Числове обґрунтування не повернуто окремим полем.",
                               "verification_method": "Перевірити гіпотезу окремим розрахунком на даних."})
            elif isinstance(item, dict):
                result.append({
                    "hypothesis": str(item.get("hypothesis", item.get("гіпотеза", ""))),
                    "numerical_basis": str(item.get("numerical_basis", item.get("числове_обґрунтування", item.get("обґрунтування", "")))),
                    "verification_method": str(item.get("verification_method", item.get("спосіб_перевірки", item.get("перевірка", ""))))
                })
        result = [x for x in result if x["hypothesis"]]
        return result or None

    def suggest_hypotheses(self, tables, n=7):
        ev = self._evidence(tables)
        count = max(5, min(n, 10))
        prompt = (
            f"Запропонуй рівно {count} перевірюваних продуктових гіпотез українською. "
            "Поверни ЛИШЕ коректний JSON-масив об'єктів. Кожен об'єкт має рівно три поля: "
            "hypothesis (формулювання гіпотези), numerical_basis (числове обґрунтування з конкретними "
            "значеннями з evidence), verification_method (конкретний спосіб перевірки на наявних даних). "
            "Не вигадуй цифр. Якщо даних недостатньо, прямо зазнач це в числовому обґрунтуванні. "
            "Не плутай кореляцію з причинністю."
        )
        raw = self._ask_llm(prompt, ev)
        parsed = self._parse_hypotheses(raw) if raw and not raw.startswith("LLM_ERROR:") else None
        if parsed:
            return {"evidence": ev, "hypotheses": parsed[:count], "source": "Gemini"}

        rate = ev['paying_users'] / ev['registered_users'] * 100 if ev['registered_users'] else 0
        items = [{
            "hypothesis": "Платіжна конверсія може відрізнятися між платформами.",
            "numerical_basis": f"Загалом платниками стали {ev['paying_users']} із {ev['registered_users']} користувачів ({rate:.2f}%).",
            "verification_method": "Об'єднати registrations і payments за user_id та порівняти частку платників для кожного app."
        }]
        platforms = list(ev['revenue_by_platform'].items())
        if len(platforms) >= 2:
            top = max(platforms, key=lambda x: x[1]); low = min(platforms, key=lambda x: x[1])
            items.append({
                "hypothesis": f"Виручка платформи {top[0]} може бути вищою через більшу кількість платників або вищий середній чек.",
                "numerical_basis": f"Виручка: {top[0]} — ${top[1]:,.2f}; {low[0]} — ${low[1]:,.2f}.",
                "verification_method": "Для кожної платформи окремо розрахувати кількість платників, конверсію та ARPPU."
            })
        for country, value in list(ev['revenue_by_country_top10'].items())[:max(0, count-len(items))]:
            items.append({
                "hypothesis": f"Країна {country} може бути одним із ключових ринків за виручкою.",
                "numerical_basis": f"Виручка з країни {country} становить ${value:,.2f}.",
                "verification_method": "Порівняти країну з іншими за кількістю зареєстрованих користувачів, платіжною конверсією та ARPPU."
            })
        while len(items) < 5:
            items.append({
                "hypothesis": "Тривалість сесій може відрізнятися між платформами.",
                "numerical_basis": f"Описова статистика тривалості сесій: середнє {ev['session_duration'].get('mean', 'н/д')}, медіана {ev['session_duration'].get('50%', 'н/д')}.",
                "verification_method": "Об'єднати sessions з registrations та порівняти середню й медіанну тривалість за app."
            })
        return {"evidence": ev, "hypotheses": items[:count], "source": "Python fallback"}

    def explain_metric_drop(self, tables, metric='revenue', period='daily', start_date=None, end_date=None):
        r = tables['registrations']
        if metric == 'revenue':
            d = tables['payments'].merge(r[['user_id', 'app', 'country_code']], on='user_id', how='left')
            date, value = 'pay_dt', 'amount_usd'
        elif metric == 'sessions':
            d = tables['sessions'].merge(r[['user_id', 'app', 'country_code']], on='user_id', how='left')
            date, value = 'session_start_dt', '_session_count'
        else:
            raise ValueError("metric має бути 'revenue' або 'sessions'.")
        if period not in {'daily', 'weekly'}:
            raise ValueError("period має бути 'daily' або 'weekly'.")

        d = d.copy()
        if metric == 'sessions':
            d['_session_count'] = 1
        d[date] = pd.to_datetime(d[date], errors='coerce')
        d = d.dropna(subset=[date])
        start = pd.to_datetime(start_date).normalize() if start_date else None
        end = pd.to_datetime(end_date).normalize() if end_date else None
        if start is not None and end is not None and start > end:
            raise ValueError('start_date не може бути пізніше за end_date.')
        if start is not None:
            d = d[d[date] >= start]
        if end is not None:
            d = d[d[date] < end + pd.Timedelta(days=1)]
        if d.empty:
            raise ValueError('За вибраний діапазон дат немає даних для цієї метрики.')

        freq = 'D' if period == 'daily' else 'W-SUN'
        d['period'] = d[date].dt.to_period(freq).astype(str)
        totals = d.groupby('period')[value].sum().sort_index()
        if len(totals) < 2:
            raise ValueError('У вибраному діапазоні має бути щонайменше два різні дні/тижні з даними.')
        prev, cur = totals.index[0], totals.index[-1]
        seg = {}
        for col in ['app', 'country_code']:
            pivot = d.pivot_table(index=col, columns='period', values=value, aggfunc='sum', fill_value=0)
            if prev in pivot.columns and cur in pivot.columns:
                delta = (pivot[cur] - pivot[prev]).sort_values()
                seg[col] = {
                    'negative': delta.head(5).to_dict(),
                    'positive': delta.tail(5).sort_values(ascending=False).to_dict()
                }
        change = float(totals[cur] - totals[prev])
        pct = change / float(totals[prev]) * 100 if totals[prev] else None
        ev = {
            'metric': metric, 'period_type': period,
            'selected_start_date': str(start.date()) if start is not None else None,
            'selected_end_date': str(end.date()) if end is not None else None,
            'previous_period': prev, 'current_period': cur,
            'previous_value': float(totals[prev]), 'current_value': float(totals[cur]),
            'change': change, 'change_pct': pct, 'segments': seg
        }
        interpretation = self._ask_llm(
            'Поясни зміну метрики українською лише за наведеними обчисленнями. '
            'Назви сегменти з найбільшим внеском, не стверджуй причинність, запропонуй перевірки.', ev)
        if not interpretation or interpretation.startswith('LLM_ERROR:'):
            pct_text = f'{pct:.2f}%' if pct is not None else 'неможливо обчислити (початкове значення нульове)'
            interpretation = (f"Значення змінилося з {totals[prev]:.2f} ({prev}) до {totals[cur]:.2f} "
                              f"({cur}); абсолютна зміна — {change:.2f}, відносна — {pct_text}. "
                              "Сегментні внески наведені в evidence; вони описують розподіл зміни, але не доводять її причину.")
        return {'evidence': ev, 'interpretation': interpretation}

    def generate_executive_summary(self,metrics):
        text=self._ask_llm('Створи короткий executive summary українською зі структурою: Що сталося; Чому це важливо; Що робити далі. Використовуй лише передані метрики, не вигадуй значень і відділяй факти від гіпотез.',metrics)
        return text if text and not text.startswith('GEMINI_ERROR:') else 'Executive summary (локальний режим):\nФакти: '+json.dumps(metrics,ensure_ascii=False,default=str)+'\nДалі перевірити динаміку метрик у розрізі ключових сегментів.'

    @staticmethod
    def _validate_code(code):
        tree=ast.parse(code,mode='exec')
        allowed=(ast.Module,ast.Expr,ast.Assign,ast.Name,ast.Load,ast.Store,ast.Constant,ast.Call,ast.Attribute,ast.Subscript,ast.Slice,ast.List,ast.Tuple,ast.Dict,ast.BinOp,ast.UnaryOp,ast.Compare,ast.BoolOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Mod,ast.Eq,ast.NotEq,ast.Gt,ast.GtE,ast.Lt,ast.LtE,ast.And,ast.Or,ast.USub,ast.UAdd,ast.keyword)
        for node in ast.walk(tree):
            if not isinstance(node,allowed): raise ValueError(f'Недозволена конструкція: {type(node).__name__}')
            if isinstance(node,ast.Name) and node.id not in {'df','pd','result'}: raise ValueError(f'Недозволене ім’я: {node.id}')
            if isinstance(node,ast.Attribute) and node.attr.startswith('__'): raise ValueError('Dunder-атрибути заборонені.')

    def query_data(self,df,question):
        self._check(df)
        schema={'columns':list(df.columns),'dtypes':{c:str(t) for c,t in df.dtypes.items()},'sample':df.head(3).to_dict('records')}
        code=self._ask_llm('Перетвори запит на Pandas-код. Доступний DataFrame df. Запиши відповідь у result. Без import, циклів, функцій, файлових/мережевих операцій. Поверни ЛИШЕ код без Markdown.',{'question':question,'schema':schema})
        if not code or code.startswith('GEMINI_ERROR:'): 
            raise RuntimeError('Для NL-to-Pandas потрібен коректний GEMINI_API_KEY та доступ до Gemini.')
        code=re.sub(r'^```(?:python)?\s*|\s*```$','',code.strip(),flags=re.I)
        self._validate_code(code)
        scope={'df':df.copy(),'pd':pd}
        exec(compile(code,'<gemini-pandas>','exec'),{'__builtins__':{}},scope)
        if 'result' not in scope: 
            raise ValueError('Згенерований код не створив result.')
        return {'code':code,'result':scope['result']}
