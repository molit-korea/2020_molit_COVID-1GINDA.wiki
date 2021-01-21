# 신(新) 코로나 지역별 위험지표 제작 및 안전한 길찾기 플랫폼


***

## 주제

* 국민의 안전한 이동을 위해 전국 코로나 위험도를 의미하는 위험지표를 나타내고 위험지표 중 큰 비중을 차지하는 유동인구 데이터를 활용한 안전경로 안내서비스

* 안내 서비스 웹페이지 : https://dacon-project.du.r.appspot.com/


***

## 목차

### 0. 주제 선정 이유

### 1. 코로나 데이터 전처리 및 EDA 분석

1. 라이브러리 호출

2. 데이터 시각화

### 2. 교통 데이터 전처리

1. 서울시 대중교통 이용량 데이터 시각화

2. TS교통카드 정류장 이용량(DM_STTN_USEV_SMY) 데이터 전처리

3. TS교통카드 정류장(DM_STTN_T.dat) 데이터 전처리

4. 전처리한 데이터(2.2, 2.3에서 만든)들을 정류장ID로 통합

### 3.대중교통 안전경로 추천 프로세스 제작

1. 배경

2. 구현 방안

### 4. 지역별 코로나 위험지표 회귀모델 제작

1. 길찾기 프로그램 제작

2. 대중교통 Open API인 ODsay와 연동하여 Json파일 받아오기

### 5. AWS Sever 구축 및 주피터 설치

### 6. 결론

* Google Colab에서의 코딩을 위한 환경설정 진행

<pre>
<code>
from google.colab import drive
import os
drive.mount('/content/gdrive/', force_remount=True)
os.chdir("gdrive/My Drive/dacon/COVID_19")![]
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105279476-f2dd5b00-5bea-11eb-982d-a8f36d2713aa.png)

### 0. 주제 선정 이유

* 수도권은 대중교통 이용자가 일 평균 약 800만명에 달한다. 대한민국 인구의 약 5분의 1이 대중교통을 이용하는 셈이다. 이는 곧 국민 대다수가 코로나 위험에 노출되어 있다는 것을 의미한다. 영국 국민건강보험(NHS)의 COVID-19 가이드에 따르면 '근접 접촉'은 감염자 2m 이내에 15분 이상 머무르는 것을 의미한다. 따라서 과거 데이터를 통해 전철과 버스의 혼잡도를 미리 파악하여 혼잡도가 더 작은 경로를 제공하는 플랫폼을 제공함으로써 국민들의 감염확률을 줄이고자 한다. 또한 전국 코로나 감염에 위험한 지표가 될 수 있는 변수들을 찾아 회귀모델을 제작하여 종속변수가 높게 나오는 지역들을 구분하고 이를 통해 효과적인 방역에 보탬이 되고자 한다.

출처 : https://www.bbc.com/korean/news-51829809, "코로나19: 대중교통을 이용해도 안전할까?", 레이철 슈레어

## 1. 코로나 데이터 전처리 및 EDA 분석

### 1.1 라이브러리 호출

<pre>
<code>
# !pip install folium
# !pip install jupyter_contrib_nbextensions && jupyter contrib nbextension install --user
# %config InlineBackend.figure_format = 'retina'
# !apt -qq -y install fonts-nanum
# !pip install haversine
# !pip install plotly_express
# !pip install geopandas
# !pip install mapboxgl
# !pip install mapclassify
</code>
</pre>

<pre>
<code>
import mapboxgl
import folium
import matplotlib.font_manager as fm
import seaborn as sns
import mapclassify
import json
import requests
import datetime as dt
import pandas as pd
import numpy as np
import geopandas as gpd
from pandas import DataFrame, Series
import matplotlib.pyplot as plt
import plotly_express as px
import matplotlib as mpl
import matplotlib.font_manager as fm
import warnings
import os
import re
from random import *
from geopandas import GeoDataFrame
from sklearn.preprocessing import MaxAbsScaler,RobustScaler
import statsmodels.formula.api as sm 
import random
import seaborn as sns
import matplotlib.pyplot as plt
from haversine import haversine
from sklearn.linear_model import LinearRegression # 선형회귀모델 생성 
from sklearn.model_selection import train_test_split # train/test set 생성 
from sklearn.metrics import mean_squared_error # MSE : 평균제곱오차 - model 평가 

warnings.filterwarnings(action='ignore')
</code>
</pre>

<pre>
<code>
/usr/local/lib/python3.6/dist-packages/statsmodels/tools/_testing.py:19: FutureWarning: pandas.util.testing is deprecated. Use the functions in the public API at pandas.testing instead.
  import pandas.util.testing as tm
</code>
</pre>


### 1.2 데이터 시각화

* 데이터 불러오기

<pre>
<code>
Region = pd.read_csv('Region.csv')
Gender = pd.read_csv('TimeGender.csv') 
covid_case = pd.read_csv('Case.csv')
Patient = pd.read_csv('PatientInfo.csv')


Region.head()
</code>
</pre>



| code | province | city | latitude | longitude | elementary_school_count | kindergarten_count | university_count | academy_ratio | elderly_population_ratio | elderly_alone_ratio | nursing_home_count |  |  |  |  |  |  |  |  |  |  |
|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|-|-|-|-|-|-|-|-|-|-|
| 0 | 10000 | 서울 | 서울 | 37.566953 | 126.977977 | 607 | 830 | 48 | 1.44 | 15.38 | 5.8 | 22739 |  |  |  |  |  |  |  |  |  |
| 1 | 10010 | 서울 | 강남구 | 37.518421 | 127.047222 | 33 | 38 | 0 | 4.18 | 13.17 | 4.3 | 3088 |  |  |  |  |  |  |  |  |  |
| 2 | 10020 | 서울 | 강동구 | 37.530492 | 127.123837 | 27 | 32 | 0 | 1.54 | 14.55 | 5.4 | 1023 |  |  |  |  |  |  |  |  |  |
| 3 | 10030 | 서울 | 강북구 | 37.639938 | 127.025508 | 14 | 21 | 0 | 0.67 | 19.49 | 8.5 | 628 |  |  |  |  |  |  |  |  |  |
| 4 | 10040 | 서울 | 강서구 | 37.551166 | 126.849506 | 36 | 56 | 1 | 1.17 | 14.39 | 5.7 | 1080 |  |  |  |  |  |  |  |  |  |

**일별 성별별 누적 확진자 및 사망자 추이**

* 여성 확진자가 남성 확진자보다 더 많으나 사망자는 남자가 더 많다.


<pre>
<code>
# date 열을 데이터타임으로 변환 후 인덱스로 설정
Gender.date = pd.to_datetime(Gender.date)

Gender = Gender.set_index('date')

male = Gender.loc[Gender['sex'] == 'male',:]
female = Gender.loc[Gender['sex'] == 'female',:]
</code>
</pre>

<pre>
<code>
# 그래프 한글 환경 설정
%config InlineBackend.figure_format = 'retina'
 
# !apt -qq -y install fonts-nanum

import matplotlib.font_manager as fm
fontpath = '/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf'
font = fm.FontProperties(fname=fontpath, size=9)
plt.rc('font', family='NanumBarunGothic') 
mpl.font_manager._rebuild()


# 그래프에 쓰일 폰트 및 사이즈 지정
#font_location = 'C:/Users/ajou/Documents/NanumGothic.ttf'
#fprop = fm.FontProperties(fname=font_location)

#plt.rcParams['font.family'] = 'NanumGothic'
#plt.rcParams['font.size'] = 16
#plt.rcParams['figure.figsize'] = (20,10)
</code>
</pre>

* 일별 누적 확진자 추이 그래프

<pre>
<code>
# 그래픽 크기 설정
plt.rcParams['font.size'] = 12
plt.rcParams["figure.figsize"] = (14,8)

plt.plot(male['confirmed'],'b',label='male')
plt.plot(female['confirmed'],'r',label='female')
plt.grid()
plt.legend()
plt.title('일별 누적 확진자 추이',fontproperties=font)
plt.xlabel('Month')
plt.ylabel('누적 환자 수',fontproperties=font)
plt.show()

plt.plot(male['deceased'],'b',label='male')
plt.plot(female['deceased'],'r',label='female')
plt.grid()
plt.legend()
plt.title('일별 누적 사망자 추이',fontproperties=font)
plt.xlabel('Month')
plt.ylabel('누적 환자 수',fontproperties=font)
plt.show()
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105279960-13f27b80-5bec-11eb-891b-d98bdddef4ea.png)

![](https://user-images.githubusercontent.com/38639197/105279963-148b1200-5bec-11eb-8354-4b414db2aa47.png)



* 지역별 확진자 발생현황 그래프

<pre>
<code>
# 그래픽 크기 설정
plt.rcParams["figure.figsize"] = (18, 10)

sum_tmp = covid_case.filter(['province', 'confirmed'])
province_sum = sum_tmp.groupby(['province']).sum()

# 지역별 확진자 발생현황 Bar 그래프 생성
province_sum['confirmed'].plot.bar(color='#AD8EDB', rot=0, width=0.5)
plt.grid()
plt.legend()
plt.title("지역별 확진자 발생현황",fontproperties=font)
plt.xlabel("지역",fontproperties=font)
plt.ylabel("확진자 수")
xpos = np.arange(len(province_sum.index))
plt.xticks(xpos,list(province_sum.index))

for x,y in enumerate(list(province_sum['confirmed'])):
    num = "%d명"%y
    plt.text(x, y, num, fontsize=11, color='#5D5D5D', horizontalalignment='center', verticalalignment='bottom')

plt.show()
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105280200-8a8f7900-5bec-11eb-8db8-c87599365c88.png)

* 지역별 집단 감염 발생현황 그래프

<pre>
<code>
# 그래픽 크기 설정
plt.rcParams["figure.figsize"] = (12, 5)

# 집단 감염이 많이 일어난 지역을 기준으로 데이터 분할
covid_group_tmp = covid_case[covid_case.group==True]
covid_group = covid_group_tmp[covid_group_tmp.confirmed>=30]
covid_group

# 집단 감염이 많이 일어난 지역 파악을 위한 그래프 출력 (한번에 30명 이상의 집단 감염이 있었던 사례)
group_sum_tmp = covid_group.filter(['province', 'confirmed'])
group_province_sum = group_sum_tmp.groupby(['province']).sum()

group_province_sum['confirmed'].plot.bar(color='#AD8EDB', rot=0, width=0.5)
plt.grid()
plt.legend()
plt.title("지역별 집단 감염 발생현황")
plt.xlabel("지역")
plt.ylabel("확진자 수")
xpos = np.arange(len(group_province_sum.index))
plt.xticks(xpos,list(group_province_sum.index))

for x,y in enumerate(list(group_province_sum['confirmed'])):
    num = "%d명"%y
    plt.text(x, y, num, fontsize=11, color='#5D5D5D', horizontalalignment='center', verticalalignment='bottom')

plt.show()
</code>
</pre>

![](https://user-images.githubusercontent.com/38639197/105280257-b14daf80-5bec-11eb-98ea-e1671b1b7842.png)

* 집단 감염 사례 2위 ~ 6위 그래프
  * 집단 감염 사례의 압도적인 비중을 신천지 사태가 차지하므로 이를 제외한 결과의 분포를 확인한다.


<pre>
<code>
# 그래픽 크기 설정
plt.rcParams["figure.figsize"] = (15, 7)

# 집단 감염 사례 상위 6개 확인
groupcase = covid_group_tmp.filter(['infection_case', 'confirmed'])
groupcase_tmp = groupcase.groupby(['infection_case']).sum()

groupcase_top6 = groupcase_tmp.sort_values('confirmed',ascending=False).head(6)

# 신천지 사례는 이미 독보적이므로 그를 제외한 다섯 가지 사례에 대한 pie chart 생성
groupcase_top = groupcase_top6.iloc[1:7,:]

c_map = plt.get_cmap('Spectral')
col = [c_map(i) for i in np.linspace(0, 1, 5)]

plt.title("집단 감염 사례 2위 - 6위")
plt.pie(groupcase_top.confirmed, labels=list(groupcase_top.index), autopct='%1.1f%%', shadow=True, colors=col)
plt.show()
</code>
</pre>





<pre>
<code>

</code>
</pre>

<pre>
<code>

</code>
</pre>