# Apostila — Modelagem de Risco de Crédito em Python

## Apresentação

Esta apostila foi escrita para quem quer **entender de verdade** como se constrói um modelo de risco de crédito, e não apenas decorar comandos. Ela parte do zero: o que é crédito, por que alguém deixa de pagar, como medir esse risco com números e como transformar esses números em decisões de negócio. Depois, entra na parte técnica: preparar dados, treinar modelos de machine learning, avaliá-los e colocá-los em uso, com os cuidados que bancos e reguladores exigem.

### Para quem é

- Para quem vai participar de um **processo seletivo** em risco de crédito, modelagem estatística ou ciência de dados em bancos, fintechs, cooperativas ou varejo.
- Para quem já sabe um pouco de Python, mas nunca aplicou em crédito.
- Para quem vem da área de negócios e quer entender o que os modelos fazem "por dentro".

Não é preciso saber estatística avançada. Sempre que aparece uma fórmula, ela vem acompanhada de uma explicação em palavras e de um exemplo com números.

### Como a apostila está organizada

| Parte | Capítulos | O que você aprende | Notebook |
|---|---|---|---|
| Fundamentos | 1 e 2 | Conceitos de risco de crédito e as ferramentas de Python | — |
| Dados | 3 | Explorar, limpar e preparar a base | 01 |
| Modelos | 4, 5 e 6 | Regressão logística, métricas de avaliação e XGBoost | 02 e 03 |
| Uso no negócio | 7 e 8 | Calibração, política de aprovação e perda esperada | 04 |
| Padrão de mercado | 9, 10 e 11 | Scorecards, validação, monitoramento e regulação | 05 |
| Entrevista | 12 | Roteiro de estudo, perguntas e um caso completo | — |

No fim há um **glossário** e as **respostas dos exercícios**.

### Como estudar com ela

1. Leia o capítulo com calma, sem pular os exemplos numéricos: são eles que fixam o conceito.
2. Abra o notebook indicado e rode célula por célula, comparando o resultado com o que o texto explicou.
3. Faça os exercícios de "Teste seu conhecimento" sem consultar as respostas. Depois confira no apêndice.
4. Antes da entrevista, releia os resumos de cada capítulo e o capítulo 12.

> **Dica:** os números citados ao longo do texto (AUC, bad rate, perda esperada) são os resultados reais dos notebooks deste curso. Se você rodar os notebooks, verá os mesmos valores.

## 1. Fundamentos de risco de crédito

**Neste capítulo você vai aprender:** o que é risco de crédito, o que significa "default", quais são os três componentes da perda (PD, LGD e EAD), a diferença entre perda esperada e inesperada, e em que pontos da vida de um empréstimo os modelos são usados.

### 1.1 O que é crédito e por que existe risco

Conceder crédito é **entregar dinheiro hoje em troca de uma promessa de pagamento no futuro**. Um banco que empresta R$ 10.000 por 12 meses está apostando que, ao longo desse ano, o cliente terá renda e disposição para devolver o valor com juros.

O problema é que o futuro é incerto. O cliente pode perder o emprego, ficar doente, se endividar demais em outros lugares ou simplesmente decidir não pagar. **Risco de crédito é a possibilidade de perda causada pelo não cumprimento dessa promessa**: o cliente não paga, paga com atraso ou paga só uma parte.

Esse risco está presente em praticamente todo o sistema financeiro:

- **Bancos e fintechs:** empréstimo pessoal, cartão de crédito, cheque especial, financiamento de veículos e imóveis, crédito para empresas.
- **Varejo:** crediário de lojas, cartões de loja, "compre agora, pague depois".
- **Cooperativas de crédito**, **financeiras** e **empresas de meios de pagamento**.
- **Empresas em geral**, quando vendem a prazo para outras empresas.

Como o risco não pode ser eliminado, a pergunta central passa a ser: **como medir esse risco antes de emprestar e cobrar um preço justo por ele?** É aí que entram os modelos.

### 1.2 O que é default (inadimplência)

**Default** é o evento de inadimplência: o momento em que se considera que o cliente não vai honrar a dívida. Cada instituição precisa definir exatamente o que conta como default, porque essa definição vira a **variável que o modelo tenta prever**.

A definição mais usada, adotada pelo Acordo de Basileia e pelo Banco Central do Brasil, considera default quando ocorre **qualquer um** destes eventos:

- **Atraso superior a 90 dias** em uma obrigação relevante.
- **Indícios de que a dívida não será paga integralmente** sem executar garantias, como pedido de recuperação judicial ou falência, renegociação forçada por dificuldade financeira, ou baixa da dívida como prejuízo.

**Por que 90 dias?** Atrasos curtos (5, 10, 30 dias) muitas vezes são esquecimento ou falta de dinheiro momentânea, e a maioria desses clientes volta a pagar. Depois de 90 dias, a chance de recuperação cai muito. O corte de 90 dias separa o "atraso" do "problema real".

> **Atenção:** em um processo seletivo, se perguntarem "como você definiria o default?", não responda só "quem não pagou". Diga o critério (ex.: atraso acima de 90 dias), o **horizonte** (ex.: dentro de 12 meses após a concessão) e o que acontece com casos especiais (renegociações, fraudes, óbitos).

Neste curso, a coluna `loan_status` da base indica o default: **1 = deu default**, **0 = pagou em dia (adimplente)**.

### 1.3 Os três componentes da perda: PD, LGD e EAD

Quando um cliente dá default, quanto a instituição perde? Depende de três perguntas, cada uma com um nome técnico.

**PD (Probability of Default), a probabilidade de default.** Qual a chance de este cliente entrar em default dentro de um horizonte de tempo, normalmente 12 meses? É um número entre 0 e 1 (ou entre 0% e 100%). Um cliente com PD de 4% tem, em média, 4 chances em 100 de dar default no próximo ano. **A PD é o principal objeto deste curso: todos os modelos que vamos construir estimam a PD.**

**EAD (Exposure at Default), a exposição no momento do default.** Se o cliente der default, quanto ele estará devendo naquele momento? Num empréstimo parcelado, a exposição vai caindo à medida que as parcelas são pagas. Num cartão de crédito, pode subir, porque o cliente costuma usar mais o limite justamente quando está em dificuldade.

**LGD (Loss Given Default), a perda dado o default.** Do valor exposto, que fração será efetivamente perdida depois de todo o esforço de cobrança, renegociação e execução de garantias? Se de R$ 10.000 a instituição consegue recuperar R$ 5.500, a LGD é de 45%. A LGD depende muito do tipo de operação: um financiamento imobiliário com o imóvel como garantia tem LGD baixa (10% a 25%); um empréstimo pessoal sem garantia tem LGD alta (40% a 70% ou mais).

### 1.4 A perda esperada

Juntando os três componentes, chega-se à fórmula mais importante do risco de crédito:

```
Perda Esperada (EL) = PD × LGD × EAD
```

**Exemplo 1: um único empréstimo.** Um cliente pede R$ 10.000. O modelo estima PD de 4%, e a experiência da instituição indica LGD de 45% para esse produto.

```
EL = 0,04 × 0,45 × 10.000 = R$ 180
```

Isso não significa que o banco vai perder R$ 180 com esse cliente. Na prática, ou o cliente paga tudo (perda zero, com 96% de chance), ou dá default (perda de cerca de R$ 4.500, com 4% de chance). Os R$ 180 são a **média** do que se perderia se houvesse muitos clientes iguais a ele.

**Exemplo 2: uma carteira.** Uma fintech tem 1.000 empréstimos de R$ 10.000 cada, todos com PD de 5% e LGD de 60%.

```
EL da carteira = 1.000 × (0,05 × 0,60 × 10.000) = 1.000 × 300 = R$ 300.000
```

A instituição deve esperar perder cerca de R$ 300 mil com essa carteira em um ano. Esse valor precisa ser coberto pelos juros cobrados e reservado como **provisão** no balanço.

**Por que a perda esperada importa tanto?**

- **Preço:** a taxa de juros precisa cobrir o custo do dinheiro, os custos operacionais, a perda esperada e ainda deixar margem. Cliente com PD maior paga juros maiores. É o que se chama **precificação baseada em risco**.
- **Provisão:** as normas contábeis (IFRS 9 e, no Brasil, a Resolução CMN 4.966) exigem que a instituição reserve a perda esperada antes que ela aconteça.
- **Decisão:** se a perda esperada for maior que o lucro esperado, não vale a pena emprestar.

### 1.5 Perda esperada × perda inesperada

A perda esperada é a **média**. Mas em alguns anos a perda real fica muito acima da média: numa recessão, por exemplo, a inadimplência de toda a carteira sobe ao mesmo tempo. Essa diferença entre a perda real e a média é a **perda inesperada**.

| | Perda esperada | Perda inesperada |
|---|---|---|
| O que é | A média de longo prazo | A variação acima da média em anos ruins |
| Como é coberta | Pelos juros e pela provisão | Pelo **capital** da instituição |
| Quem regula | Normas contábeis (IFRS 9, CMN 4.966) | Acordo de Basileia (capital mínimo) |

Uma analogia: num restaurante, sabe-se que, em média, 2% dos pratos vão para o lixo por erro de preparo. Isso entra no preço do cardápio (perda esperada). Mas, se a geladeira quebrar e estragar o estoque inteiro, é preciso ter uma reserva de dinheiro para sobreviver (perda inesperada, coberta pelo capital).

### 1.6 Onde os modelos de risco são usados

Os modelos acompanham todo o ciclo de vida de um cliente:

1. **Concessão (application scoring):** o cliente pede crédito pela primeira vez. Com os dados do pedido e do birô de crédito, o modelo estima a PD e ajuda a decidir se aprova, quanto aprova e com que taxa. **É o tipo de modelo construído neste curso.**
2. **Comportamento (behavior scoring):** para quem já é cliente, o modelo usa o histórico de pagamentos para revisar limites, oferecer novos produtos ou antecipar problemas.
3. **Cobrança (collection scoring):** para quem já atrasou, o modelo estima a chance de pagar e ajuda a decidir o tipo de cobrança (mensagem, ligação, acordo, cobrança judicial).
4. **Provisão e capital:** os modelos de PD, LGD e EAD calculam quanto a instituição deve provisionar e quanto capital precisa manter.
5. **Fraude:** modelos parecidos identificam pedidos feitos por fraudadores, que são um problema diferente: a pessoa nunca teve intenção de pagar.

### 1.7 De onde vêm os dados

- **Dados do pedido (cadastrais):** idade, renda, profissão, tempo de emprego, tipo de moradia, finalidade do empréstimo, valor pedido.
- **Dados de birô de crédito:** no Brasil, Serasa Experian, SPC Brasil, Boa Vista e Quod. Trazem restrições (dívidas negativadas), consultas recentes, score de mercado e, com o **Cadastro Positivo**, o histórico de contas pagas em dia.
- **SCR (Sistema de Informações de Crédito do Banco Central):** mostra o endividamento do cliente em todo o sistema financeiro, com autorização dele.
- **Dados internos:** relacionamento com a instituição, movimentação da conta, pagamentos anteriores.
- **Open Finance:** com o consentimento do cliente, dados de contas em outras instituições.
- **Dados alternativos:** pagamento de contas de consumo, dados de celular, comportamento de compra. Exigem cuidado redobrado com privacidade e discriminação.

> **Importante:** a **LGPD** (Lei Geral de Proteção de Dados) exige base legal para usar dados pessoais, e a **proteção ao crédito** é uma das bases previstas. Variáveis como raça, religião, orientação sexual e origem étnica **nunca** podem ser usadas, nem de forma indireta.

### Resumo do capítulo

- Risco de crédito é a possibilidade de perda porque o cliente não cumpre o que prometeu.
- Default é o evento de inadimplência, em geral definido como atraso acima de 90 dias.
- A perda esperada é `PD × LGD × EAD`. O curso modela a **PD**.
- A perda esperada é coberta por juros e provisão; a inesperada, pelo capital.
- Modelos são usados na concessão, no comportamento, na cobrança, na provisão e no capital.

### Teste seu conhecimento

1. Um empréstimo de R$ 20.000 tem PD de 3% e LGD de 50%. Qual é a perda esperada?
2. Por que a LGD de um financiamento imobiliário costuma ser menor que a de um empréstimo pessoal?
3. Um colega diz: "a perda esperada desse cliente é R$ 180, então vamos perder R$ 180 com ele". O que está errado nessa frase?
4. Qual a diferença entre um modelo de concessão e um modelo de comportamento?

## 2. Ferramentas: Python para modelagem de crédito

**Neste capítulo você vai aprender:** quais bibliotecas de Python o curso usa, para que serve cada uma e o padrão de uso dos modelos no scikit-learn, que se repete em todos os notebooks.

### 2.1 O ambiente

O curso usa o **Jupyter**, um ambiente em que o código é dividido em **células**. Cada célula é executada separadamente e mostra o resultado logo abaixo: uma tabela, um gráfico ou um número. Isso permite avançar passo a passo, como num caderno de laboratório. Por isso os arquivos se chamam **notebooks** (extensão `.ipynb`).

Para abrir os notebooks: VS Code (com a extensão Jupyter), JupyterLab (`jupyter lab`) ou Google Colab.

### 2.2 As bibliotecas

| Biblioteca | Para que serve | Exemplos de uso no curso |
|---|---|---|
| **pandas** | Manipular tabelas de dados (DataFrames) | ler o CSV, filtrar linhas, tabelas cruzadas |
| **numpy** | Cálculos numéricos com vetores | médias, quantis, arredondamentos |
| **matplotlib** | Gráficos | histogramas, curva ROC, curva de calibração |
| **scikit-learn** | Machine learning clássico | regressão logística, divisão treino/teste, métricas |
| **xgboost** | Gradient boosting de alta performance | o modelo de árvores do capítulo 6 |

### 2.3 O básico de pandas que você vai usar

Um **DataFrame** é uma tabela: cada linha é um empréstimo e cada coluna é uma característica.

```python
import pandas as pd
cr_loan = pd.read_csv("../dados/cr_loan2.csv")   # lê o arquivo
cr_loan.head()                                    # mostra as 5 primeiras linhas
cr_loan.shape                                     # (linhas, colunas)
cr_loan["loan_status"].mean()                     # média da coluna = taxa de default
cr_loan[cr_loan["person_age"] > 100]              # filtra linhas
```

Duas funções aparecem o tempo todo:

- `pd.crosstab(linhas, colunas)` monta uma **tabela cruzada**, contando quantos casos há em cada combinação. Com `normalize="index"`, mostra proporções por linha, o que dá a taxa de default de cada grupo.
- `pd.get_dummies(df)` transforma colunas de texto em colunas 0/1 (o **one-hot encoding**, explicado no capítulo 4).

### 2.4 O padrão do scikit-learn: fit, predict e predict_proba

Todos os modelos do scikit-learn (e o XGBoost, que segue o mesmo padrão) funcionam em três passos:

```python
from sklearn.linear_model import LogisticRegression

modelo = LogisticRegression()            # 1. cria o modelo (ainda "vazio")
modelo.fit(X_train, y_train)             # 2. treina: aprende com os dados
pd_cliente = modelo.predict_proba(X_test)[:, 1]   # 3. prevê a probabilidade de default
```

- **X** é a tabela de **variáveis explicativas** (as características dos clientes).
- **y** é a **variável-alvo** (o que queremos prever: `loan_status`).
- `fit` é o treinamento: o modelo ajusta seus parâmetros para que as previsões fiquem o mais próximas possível do `y` real.
- `predict_proba` devolve duas colunas: a probabilidade de ser 0 (adimplente) e a de ser 1 (default). A coluna `[:, 1]` é a **PD**.
- `predict` devolve diretamente 0 ou 1, usando um corte de 50%. Em crédito quase nunca usamos esse corte padrão (veja o capítulo 5).

### 2.5 Reprodutibilidade

Vários passos envolvem sorteio: dividir treino e teste, sortear amostras, construir árvores. O parâmetro `random_state=123` (ou `seed`) fixa esse sorteio, de modo que, rodando de novo, o resultado é o mesmo. Em projetos reais isso é obrigatório: um validador precisa conseguir reproduzir exatamente o seu modelo.

### Resumo do capítulo

- Os notebooks permitem executar o código passo a passo e ver os resultados.
- pandas cuida dos dados; scikit-learn e xgboost, dos modelos; matplotlib, dos gráficos.
- O padrão é sempre: criar o modelo, `fit` para treinar, `predict_proba` para obter a PD.
- Fixar `random_state` garante que os resultados possam ser reproduzidos.

## 3. Dados de crédito: exploração e preparação

> Prática: notebook `01_explorando_e_preparando_dados.ipynb`

**Neste capítulo você vai aprender:** como é a base de dados do curso, como explorá-la para entender o risco, como encontrar e tratar valores errados (outliers) e dados faltantes, e por que separar dados de treino e de teste.

Na prática, **a maior parte do tempo de um projeto de modelagem é gasta com dados**, não com o modelo. Um modelo sofisticado treinado com dados ruins produz previsões ruins. Em inglês se diz *garbage in, garbage out*: entra lixo, sai lixo.

### 3.1 A base do curso

A base `cr_loan2.csv` tem **32.581 empréstimos** e 12 colunas. Cada linha é um empréstimo já concedido, do qual se sabe o desfecho: pagou ou deu default.

| Coluna | Significado | Como interpretar |
|---|---|---|
| `person_age` | Idade do cliente | Jovens costumam ter menos histórico e renda mais instável |
| `person_income` | Renda anual | Mais renda, em geral, mais capacidade de pagamento |
| `person_home_ownership` | Situação de moradia | RENT (aluga), OWN (própria), MORTGAGE (financiada), OTHER |
| `person_emp_length` | Tempo no emprego atual, em anos | Mais tempo, mais estabilidade |
| `loan_intent` | Finalidade do empréstimo | Educação, saúde, negócio próprio, pessoal, quitar dívidas, reforma |
| `loan_grade` | Nota de risco atribuída na concessão | De A (melhor) a G (pior) |
| `loan_amnt` | Valor emprestado | |
| `loan_int_rate` | Taxa de juros anual (%) | Juros maiores costumam indicar risco maior percebido |
| `loan_status` | **Variável-alvo:** 1 = default, 0 = adimplente | É o que o modelo vai prever |
| `loan_percent_income` | Valor do empréstimo dividido pela renda | Mede o **comprometimento**: 0,30 = o empréstimo equivale a 30% da renda anual |
| `cb_person_default_on_file` | Já teve default registrado no birô? (Y/N) | Comportamento passado é um forte indicador |
| `cb_person_cred_hist_length` | Anos de histórico de crédito | Mais histórico, mais informação sobre o cliente |

> **Sobre a base:** ela é **sintética**, gerada por computador com o mesmo formato da base pública "Credit Risk Dataset" (Kaggle), muito usada em cursos do tema. Os padrões de risco foram construídos para se comportar como dados reais, incluindo erros propositais para você aprender a tratá-los.

**Variáveis numéricas e categóricas.** Algumas colunas são números (idade, renda); outras são categorias em texto (moradia, finalidade, nota). Essa diferença importa, porque os modelos só trabalham com números, e as categorias precisarão ser transformadas (capítulo 4).

### 3.2 Primeiro olhar: a taxa de default

A primeira pergunta é sempre: **quantos deram default?**

```python
cr_loan["loan_status"].value_counts(normalize=True)
# 0    0.782   (78,2% adimplentes)
# 1    0.218   (21,8% default)
```

Cerca de **22%** dos empréstimos da base deram default. Isso é bem alto para um banco tradicional (onde taxas de 2% a 8% são comuns), mas típico de bases de estudo e de alguns segmentos de crédito sem garantia.

O ponto importante é que as classes são **desbalanceadas**: há muito mais adimplentes que inadimplentes. Isso vai afetar a forma de avaliar os modelos (capítulo 5) e pode exigir técnicas específicas (capítulo 6).

### 3.3 Análise exploratória (EDA)

A **análise exploratória de dados** (EDA, de *Exploratory Data Analysis*) é a etapa em que você "conversa" com os dados antes de modelar. Quatro perguntas guiam essa conversa.

**Pergunta 1: como cada variável se distribui?** Um **histograma** divide os valores em faixas e mostra quantos casos caem em cada uma. No histograma do valor dos empréstimos, você verá que a maioria está entre R$ 3.000 e R$ 15.000, com poucos valores muito altos: uma distribuição "com cauda à direita", comum em valores monetários.

**Pergunta 2: como cada variável se relaciona com o default?** É a pergunta mais importante. Para variáveis categóricas, a ferramenta é a **tabela cruzada** com proporções:

```python
pd.crosstab(cr_loan["loan_grade"], cr_loan["loan_status"], normalize="index")
```

Resultado aproximado na base do curso:

| Nota | % adimplente | % default |
|---|---|---|
| A | 90% | 10% |
| B | 84% | 16% |
| C | 78% | 22% |
| D | 63% | 37% |
| E | 55% | 45% |
| F | 46% | 54% |
| G | 36% | 64% |

**Como ler:** entre os empréstimos de nota A, 10% deram default; entre os de nota G, 64%. A taxa cresce de forma consistente de A para G, o que mostra que a nota é uma variável **muito informativa** sobre o risco. Quando uma variável apresenta esse tipo de padrão crescente ou decrescente, dizemos que ela tem **relação monotônica** com o default, o que é desejável.

Para variáveis numéricas, o **boxplot** compara as distribuições dos dois grupos. No boxplot de `loan_percent_income` por status, a "caixa" dos inadimplentes fica mais alta: quem compromete uma fatia maior da renda dá mais default.

**Pergunta 3: há interações entre variáveis?** Às vezes o efeito de uma variável depende de outra. Uma tabela cruzada com duas colunas mostra isso:

```python
pd.crosstab(cr_loan["person_home_ownership"],
            [cr_loan["loan_status"], cr_loan["loan_grade"]])
```

Na base do curso, por exemplo, quem **aluga e tem nota D ou pior** tem risco bem maior do que a soma dos dois efeitos separados sugeriria. Esse tipo de interação é justamente o que os modelos de árvore (capítulo 6) capturam melhor.

**Pergunta 4: os dados fazem sentido?** Um gráfico de dispersão de renda contra idade revela pontos estranhos: pessoas com mais de 120 anos. Isso nos leva aos outliers.

### 3.4 Outliers: valores fora do padrão

Um **outlier** é um valor muito diferente da maioria. Existem dois tipos, e eles pedem tratamentos diferentes:

| Tipo | Exemplos na base | O que fazer |
|---|---|---|
| **Erro ou valor impossível** | Idade de 144 anos; 123 anos de emprego | Remover a linha ou corrigir o valor |
| **Valor raro, mas real** | Renda anual de R$ 2 milhões | Manter. Se atrapalhar, usar faixas ou transformação logarítmica |

**Como encontrar outliers.**

1. **Regras de negócio:** o que é impossível? Ninguém trabalha há 123 anos. Ninguém pede empréstimo com 144 anos.
2. **Tabelas cruzadas com o máximo:** `pd.crosstab(..., values=cr_loan["person_emp_length"], aggfunc="max")` mostra o maior tempo de emprego por grupo e evidencia o 123.
3. **Regra do IQR (intervalo interquartil):** calcula-se o primeiro quartil (Q1, abaixo do qual estão 25% dos dados) e o terceiro (Q3, abaixo do qual estão 75%). O IQR é Q3 − Q1. Valores abaixo de `Q1 − 1,5 × IQR` ou acima de `Q3 + 1,5 × IQR` são considerados atípicos.

**Exemplo da regra do IQR.** Para a renda, suponha Q1 = R$ 38.000 e Q3 = R$ 80.000.

```
IQR = 80.000 − 38.000 = 42.000
Limite superior = 80.000 + 1,5 × 42.000 = 143.000
```

Pela regra, toda renda acima de R$ 143.000 seria outlier. Mas pessoas com renda alta existem! No notebook, a regra marca **milhares** de rendas como atípicas. Por isso a lição: **métodos estatísticos servem para investigar, não para apagar automaticamente.** Só removemos o que é comprovadamente erro.

No notebook 01, são removidas **2 linhas** com tempo de emprego acima de 60 anos e **4 linhas** com idade acima de 100 anos.

### 3.5 Dados faltantes

Dados faltantes (valores vazios, representados como `NaN` no pandas) são muito comuns: o cliente não informou, o sistema falhou, a informação não existia. Na base do curso, faltam cerca de **2,7%** dos valores de tempo de emprego e **9,6%** das taxas de juros.

```python
cr_loan.isnull().sum()   # conta os faltantes de cada coluna
```

**Por que o dado falta?** Antes de tratar, vale pensar no motivo:

- **Ao acaso:** uma falha de sistema apagou alguns registros. Tratar é simples.
- **Por um motivo ligado a outras variáveis:** por exemplo, autônomos deixam o tempo de emprego em branco com mais frequência.
- **Por um motivo ligado ao próprio risco:** clientes com problemas omitem informações de propósito. Nesse caso, **o fato de faltar já é informação** e pode ajudar a prever o default.

**As estratégias de tratamento:**

| Estratégia | Como funciona | Quando usar | Cuidado |
|---|---|---|---|
| **Imputar** | Preencher com a mediana, a média ou a categoria mais comum | Poucos faltantes, variável não crítica | Reduz a variação natural dos dados |
| **Remover linhas** | Descartar os registros incompletos | Quando o valor não pode ser "inventado" | Perde dados e pode criar viés |
| **Manter o vazio** | Deixar `NaN`; alguns modelos aceitam | XGBoost trata faltantes sozinho | A regressão logística não aceita |
| **Criar um indicador** | Nova coluna: 1 se faltava, 0 se não | Quando faltar é informativo | Aumenta o número de colunas |

**O que o curso faz:**

- **Tempo de emprego:** preenche com a **mediana**. Por que a mediana e não a média? Porque a mediana não é puxada por valores extremos. Se nove pessoas têm 2 anos de emprego e uma tem 40, a média é 5,8 anos, mas a mediana continua 2.
- **Taxa de juros:** **remove** as linhas. A taxa é uma variável muito importante e diretamente ligada ao risco; preenchê-la com um valor médio poderia distorcer o modelo. Com essa remoção saem **3.168 linhas**.

Ao final da limpeza, a base fica com **29.407 empréstimos** e nenhum valor faltante, e é salva como `cr_loan_clean.csv`.

### 3.6 Treino e teste: por que separar

Imagine um professor que dá aos alunos a lista de exercícios e, na prova, repete exatamente as mesmas questões. Um aluno que decorou as respostas tira 10, mas isso não mostra que ele aprendeu. Com modelos é igual: **avaliar um modelo nos mesmos dados em que ele foi treinado dá uma falsa impressão de qualidade.**

Por isso dividimos a base em duas partes:

- **Treino (60% no curso):** o modelo aprende com esses dados.
- **Teste (40%):** dados que o modelo nunca viu, usados só para avaliar.

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=123)
```

Em projetos reais, além dessa divisão aleatória, faz-se uma validação **fora do tempo** (*out-of-time*): treina-se com empréstimos concedidos, por exemplo, em 2022 e 2023, e testa-se com os de 2024. Isso simula o uso real, em que o modelo sempre prevê o futuro.

### 3.7 Vazamento de dados (data leakage)

**Vazamento** acontece quando o modelo tem acesso, durante o treino, a informações que não estariam disponíveis no momento real da decisão. O resultado é um modelo que parece excelente no teste e fracassa em produção.

Exemplos clássicos em crédito:

- Usar uma variável como "número de parcelas em atraso hoje" para prever um default que aconteceu depois da concessão. Essa informação não existia quando o crédito foi aprovado.
- Calcular a mediana para preencher faltantes usando a base inteira (treino + teste). O teste "vaza" para o treino.
- Variáveis criadas pela própria área de cobrança, que só existem para quem já atrasou.

> **Sinal de alerta:** se um modelo de concessão apresenta AUC acima de 0,95 ou uma variável tem poder preditivo absurdamente alto, desconfie de vazamento antes de comemorar.

No curso, por simplicidade didática, a limpeza é feita antes da divisão treino/teste. Em produção, o correto é calcular qualquer estatística de limpeza **só no treino** e aplicá-la ao teste, algo que o `Pipeline` do scikit-learn faz automaticamente.

### Resumo do capítulo

- A base tem 32.581 empréstimos e cerca de 22% de default: as classes são desbalanceadas.
- A análise exploratória mostra que nota, comprometimento de renda e moradia são fortemente ligados ao default.
- Outliers impossíveis são removidos; valores raros e reais são mantidos.
- Faltantes: mediana no tempo de emprego, remoção nas taxas de juros.
- Treino e teste separados evitam uma avaliação otimista; cuidado com vazamento de dados.

### Teste seu conhecimento

1. Em uma tabela cruzada, a taxa de default de quem aluga é 28% e a de quem tem casa própria é 7%. O que isso sugere?
2. Por que a regra do IQR não deve ser usada para apagar automaticamente as rendas altas?
3. Dez clientes têm tempo de emprego de 1, 1, 2, 2, 2, 3, 3, 4, 5 e 37 anos. Calcule a média e a mediana. Qual delas é melhor para preencher faltantes?
4. Dê um exemplo de vazamento de dados em um modelo de concessão de crédito.

## 4. Regressão logística: o modelo clássico de PD

> Prática: notebook `02_regressao_logistica.ipynb`, seções 2.1 a 2.5 e 2.9

**Neste capítulo você vai aprender:** por que não se usa uma regressão linear comum para prever default, o que são odds e log-odds, como a regressão logística transforma variáveis em probabilidade, como interpretar seus coeficientes e como preparar os dados para ela.

### 4.1 O problema: prever uma probabilidade

Queremos uma fórmula que receba as características de um cliente (renda, juros, nota, moradia...) e devolva a **probabilidade de default**, um número entre 0 e 1.

A primeira ideia seria uma **regressão linear**, a conhecida "reta" que soma efeitos:

```
PD = a + b × juros
```

Mas isso tem um problema grave: uma reta não tem limites. Para juros muito altos, a fórmula pode dar PD de 1,3 (130%); para juros muito baixos, PD de −0,2 (−20%). Probabilidades assim não existem. Precisamos de uma função que "dobre" a reta para que o resultado fique sempre entre 0 e 1. A regressão logística faz exatamente isso.

### 4.2 Odds e log-odds: a linguagem das apostas

Antes da fórmula, dois conceitos que vêm das casas de apostas.

**Odds** é a razão entre a chance de algo acontecer e a chance de não acontecer:

```
odds = PD / (1 − PD)
```

| PD | Odds de default | Leitura |
|---|---|---|
| 50% | 0,50 / 0,50 = 1 | 1 mau para cada 1 bom |
| 20% | 0,20 / 0,80 = 0,25 | 1 mau para cada 4 bons |
| 10% | 0,10 / 0,90 = 0,111 | 1 mau para cada 9 bons |
| 2% | 0,02 / 0,98 = 0,0204 | 1 mau para cada 49 bons |

Enquanto a PD vai de 0 a 1, as odds vão de 0 a infinito.

O **log-odds** (também chamado de *logit*) é o logaritmo natural das odds. Ele pode assumir **qualquer valor**, de menos infinito a mais infinito:

| PD | Odds | Log-odds |
|---|---|---|
| 2% | 0,0204 | −3,89 |
| 10% | 0,111 | −2,20 |
| 20% | 0,25 | −1,39 |
| 50% | 1 | 0 |
| 80% | 4 | +1,39 |

É aqui que está o truque: como o log-odds não tem limites, **podemos modelá-lo com uma reta** sem nenhum problema.

### 4.3 A fórmula da regressão logística

A regressão logística diz que o log-odds do default é uma soma ponderada das variáveis:

```
log-odds = β0 + β1 × x1 + β2 × x2 + ... + βk × xk
```

E, para voltar do log-odds para a probabilidade, usa-se a **função sigmoide** (ou logística):

```
PD = 1 / (1 + e^(−log-odds))
```

A sigmoide tem formato de "S": para log-odds muito negativos, a PD se aproxima de 0; para log-odds muito positivos, de 1; para log-odds igual a zero, a PD é exatamente 50%.

**Exemplo completo.** Suponha um modelo simples com uma única variável, a taxa de juros, em que o treinamento encontrou `β0 = −3` e `β1 = 0,15`.

Cliente com juros de 10%:

```
log-odds = −3 + 0,15 × 10 = −1,5
PD = 1 / (1 + e^1,5) = 1 / (1 + 4,48) = 0,182  →  18,2%
```

Cliente com juros de 20%:

```
log-odds = −3 + 0,15 × 20 = 0
PD = 1 / (1 + e^0) = 1 / 2 = 0,50  →  50%
```

Cliente com juros de 6%:

```
log-odds = −3 + 0,15 × 6 = −2,1
PD = 1 / (1 + e^2,1) = 1 / (1 + 8,17) = 0,109  →  10,9%
```

### 4.4 Como interpretar os coeficientes

Cada coeficiente β diz como a variável afeta o risco:

- **β positivo:** quando a variável aumenta, o log-odds sobe e a **PD aumenta**.
- **β negativo:** quando a variável aumenta, a **PD diminui**.
- **β próximo de zero:** a variável quase não influencia.

Para uma leitura mais intuitiva, calcula-se `e^β`, a **razão de chances** (*odds ratio*): quanto as odds se multiplicam quando a variável aumenta em 1 unidade.

No exemplo, `e^0,15 = 1,162`. Cada ponto percentual a mais de juros multiplica as odds de default por 1,162, ou seja, **aumenta as chances em 16,2%**. Atenção: são as **odds** que aumentam 16,2%, não a PD.

> **Verificação de bom senso:** em crédito, os sinais dos coeficientes precisam fazer sentido para o negócio. Se o modelo disser que mais renda aumenta o risco, ou que já ter tido default no passado diminui o risco, algo está errado: variáveis muito correlacionadas entre si (multicolinearidade), erro nos dados ou vazamento. Um comitê de crédito não aprova um modelo com sinais contraintuitivos.

### 4.5 Como o modelo aprende: máxima verossimilhança

Como o computador encontra os valores dos β? Pelo método da **máxima verossimilhança**. A ideia, em palavras: o algoritmo testa combinações de coeficientes e escolhe aquela que torna os resultados observados **o mais prováveis possível**.

Na prática, isso equivale a minimizar o **log-loss** (perda logarítmica), que penaliza previsões confiantes e erradas:

- Se o cliente deu default e o modelo previu PD de 90%, a penalidade é pequena.
- Se o cliente deu default e o modelo previu PD de 1%, a penalidade é enorme.

O parâmetro `solver="lbfgs"` indica o algoritmo de otimização que faz essa busca. Às vezes ele avisa que "não convergiu", ou seja, parou antes de encontrar o melhor ponto. Isso costuma acontecer quando as variáveis estão em escalas muito diferentes (renda na casa das dezenas de milhares e percentuais entre 0 e 1). A solução é **padronizar** as variáveis (seção 4.8).

### 4.6 Do modelo simples ao completo

O notebook 02 evolui em etapas, e vale entender cada uma:

1. **Uma variável (`loan_int_rate`):** mostra a mecânica e a interpretação do coeficiente.
2. **Duas variáveis (`loan_int_rate` e `person_emp_length`):** cada coeficiente passa a medir o efeito da variável **mantendo a outra constante**.
3. **Três variáveis numéricas, com treino e teste separados.**
4. **Todas as variáveis**, incluindo as categóricas, depois do one-hot encoding.

### 4.7 Variáveis categóricas: one-hot encoding

A regressão logística só entende números. Como incluir a moradia (RENT, OWN, MORTGAGE, OTHER)? Trocar por 1, 2, 3, 4 seria um erro: o modelo entenderia que OTHER é "quatro vezes" RENT, uma ordem que não existe.

A solução é o **one-hot encoding**: cria-se uma coluna para cada categoria, com 1 quando o cliente pertence a ela e 0 caso contrário.

| Moradia original | home_RENT | home_OWN | home_MORTGAGE | home_OTHER |
|---|---|---|---|---|
| RENT | 1 | 0 | 0 | 0 |
| OWN | 0 | 1 | 0 | 0 |
| MORTGAGE | 0 | 0 | 1 | 0 |

```python
cred_num = cr_loan_clean.select_dtypes(include="number")       # colunas numéricas
cred_str = cr_loan_clean.select_dtypes(exclude="number")       # colunas de texto
cred_str_onehot = pd.get_dummies(cred_str, dtype=int)          # one-hot
cr_loan_prep = pd.concat([cred_num, cred_str_onehot], axis=1)  # junta tudo
```

Depois do one-hot, a base passa de 12 para 27 colunas.

**A armadilha das dummies.** Como as colunas de uma mesma variável sempre somam 1, uma delas é redundante: se não é RENT, nem OWN, nem OTHER, só pode ser MORTGAGE. Em modelos estatísticos clássicos (como no pacote `statsmodels`), isso causa erro, e por isso se retira uma categoria (`drop_first=True`), que vira a **categoria de referência**. No scikit-learn, a regularização padrão contorna o problema e não é obrigatório retirar.

### 4.8 Padronização e regularização

**Padronizar** é transformar cada variável para que tenha média 0 e desvio padrão 1:

```
valor padronizado = (valor − média) / desvio padrão
```

Duas vantagens: o otimizador converge melhor, e os **coeficientes ficam comparáveis** entre si. Sem padronização, o coeficiente da renda parece minúsculo apenas porque a renda está em reais, e não porque seja pouco importante.

No notebook, a padronização é feita com um `Pipeline`, que garante que a média e o desvio sejam calculados **só no treino**:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
pipe.fit(X_train, y_train)
```

Resultado no curso: a AUC (medida de qualidade explicada no capítulo 5) sobe de **0,868** para **0,881**, só por padronizar.

**Regularização** é uma penalidade que o scikit-learn aplica por padrão para impedir coeficientes exagerados. Ela reduz o risco de o modelo "decorar" o treino. O parâmetro `C` controla a força: quanto menor o `C`, mais forte a penalidade.

### 4.9 Por que a logística é o padrão do mercado

1. **Interpretável:** cada variável tem um efeito claro, com sinal que pode ser verificado.
2. **Estável:** com poucas variáveis bem escolhidas, muda pouco de uma amostra para outra.
3. **Bem calibrada:** como minimiza o log-loss, tende a produzir PDs na escala correta.
4. **Aceita por reguladores e auditores**, com décadas de uso.
5. **Vira um scorecard de pontos** (capítulo 9), fácil de explicar ao cliente e de implantar.

**A limitação:** ela supõe que cada variável tem efeito **linear no log-odds** e que os efeitos simplesmente se somam. Se o risco dá um salto quando o comprometimento de renda passa de 30%, ou se morar de aluguel só é perigoso para quem tem nota ruim, a logística sozinha não capta esses padrões. Há duas saídas: transformar as variáveis (faixas, WoE, capítulo 9) ou usar modelos de árvore (capítulo 6).

### Resumo do capítulo

- A regressão linear não serve para probabilidades; a logística modela o **log-odds** e usa a sigmoide para devolver uma PD entre 0 e 1.
- Coeficiente positivo aumenta a PD; `e^β` é a razão de chances.
- Os coeficientes são estimados por máxima verossimilhança (minimizando o log-loss).
- Categorias viram colunas 0/1 com one-hot encoding.
- Padronizar ajuda a convergência e torna os coeficientes comparáveis.

### Teste seu conhecimento

1. Um modelo tem `β0 = −2` e `β1 = 0,5` para a variável "número de consultas ao birô no último mês". Qual a PD de um cliente com 2 consultas? E com 6?
2. Qual a razão de chances desse coeficiente de 0,5? Interprete.
3. Por que não podemos simplesmente substituir as categorias de moradia por 1, 2, 3 e 4?
4. Um modelo apresenta coeficiente negativo para `cb_person_default_on_file_Y`. O que isso sugere?

## 5. Avaliando um modelo de classificação

> Prática: notebook `02_regressao_logistica.ipynb`, seções 2.6 a 2.8

**Neste capítulo você vai aprender:** como transformar uma probabilidade em decisão, como montar e ler uma matriz de confusão, o que significam precisão, recall e acurácia, por que a acurácia engana em crédito, como funcionam a curva ROC e a AUC, e como escolher o ponto de corte considerando o dinheiro em jogo.

### 5.1 Da probabilidade à decisão: o limiar

O modelo devolve uma PD para cada cliente: 3%, 18%, 61%... Mas a decisão é binária: aprovar ou negar. Para passar de um para o outro, define-se um **limiar** (*threshold* ou ponto de corte):

- PD **acima** do limiar: o modelo prevê **default** e o pedido é negado.
- PD **abaixo** do limiar: o modelo prevê **adimplente** e o pedido é aprovado.

O padrão do scikit-learn é 0,5, mas **não há nada de especial nesse número**. Em crédito, o limiar é uma **decisão de negócio**, que depende de quanto custa cada tipo de erro.

### 5.2 A matriz de confusão

A matriz de confusão cruza o que o modelo previu com o que realmente aconteceu. Considerando o default como a classe "positiva" (a que queremos detectar):

| | Previsto: adimplente | Previsto: default |
|---|---|---|
| **Real: adimplente** | **VN** (verdadeiro negativo): aprovou um bom cliente | **FP** (falso positivo): negou um bom cliente |
| **Real: default** | **FN** (falso negativo): aprovou um mau cliente | **VP** (verdadeiro positivo): negou um mau cliente |

Os dois erros têm custos muito diferentes:

- **Falso positivo:** o banco negou crédito a quem pagaria. Perdeu os juros que ganharia, e o cliente pode ir para a concorrência. É um **custo de oportunidade**.
- **Falso negativo:** o banco emprestou a quem não vai pagar. Perde boa parte do **valor emprestado**. É um **prejuízo direto**, em geral muito maior.

**Exemplo numérico.** Uma carteira de teste tem 1.000 clientes, dos quais 200 deram default. O modelo, com certo limiar, marcou 250 clientes como default. Desses 250, 140 eram mesmo inadimplentes.

| | Previsto: adimplente | Previsto: default | Total |
|---|---|---|---|
| **Real: adimplente** | VN = 690 | FP = 110 | 800 |
| **Real: default** | FN = 60 | VP = 140 | 200 |
| **Total** | 750 | 250 | 1.000 |

### 5.3 As métricas, uma a uma

Usando o exemplo acima:

**Acurácia:** proporção total de acertos.

```
Acurácia = (VP + VN) / total = (140 + 690) / 1.000 = 83%
```

**Precisão (precision) do default:** dos que o modelo apontou como default, quantos eram de fato?

```
Precisão = VP / (VP + FP) = 140 / 250 = 56%
```

Leitura: de cada 100 pedidos negados por risco, 56 seriam mesmo calotes e 44 eram bons clientes negados à toa.

**Recall (sensibilidade) do default:** dos que deram default de verdade, quantos o modelo pegou?

```
Recall = VP / (VP + FN) = 140 / 200 = 70%
```

Leitura: o modelo detectou 70% dos inadimplentes e deixou passar 30%. **Em crédito, essa costuma ser a métrica mais vigiada**, porque cada inadimplente não detectado vira prejuízo.

**Especificidade (recall dos adimplentes):** dos bons clientes, quantos foram aprovados?

```
Especificidade = VN / (VN + FP) = 690 / 800 = 86,25%
```

**F1-score:** média harmônica entre precisão e recall, útil para resumir as duas num único número.

```
F1 = 2 × (0,56 × 0,70) / (0,56 + 0,70) = 0,622
```

### 5.4 Por que a acurácia engana

Considere um "modelo" preguiçoso que aprova todo mundo, prevendo que ninguém dará default. No exemplo acima, ele acertaria todos os 800 adimplentes e erraria os 200 inadimplentes:

```
Acurácia = 800 / 1.000 = 80%
```

Um modelo que não serve para nada teria 80% de acurácia, quase o mesmo que o nosso modelo (83%)! Isso acontece porque as classes são desbalanceadas. **Em crédito, nunca avalie um modelo apenas pela acurácia.** Olhe o recall do default, a AUC e, principalmente, o impacto financeiro.

### 5.5 O relatório de classificação

O scikit-learn resume essas métricas com `classification_report`:

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, previsao, target_names=["Adimplente", "Default"]))
```

A saída mostra precisão, recall e F1 de cada classe, além do **support** (quantos casos reais há em cada classe), da acurácia e de duas médias: a **macro avg** (média simples entre as classes) e a **weighted avg** (média ponderada pelo tamanho de cada classe).

No notebook 02, a logística completa, com limiar de 0,5, detecta uma parte limitada dos defaults. Ao baixar o limiar para 0,4, o recall do default sobe e o dos adimplentes cai. Esse é o **trade-off do limiar**.

### 5.6 O trade-off do limiar

| Limiar mais baixo (ex.: 0,3) | Limiar mais alto (ex.: 0,6) |
|---|---|
| Mais clientes classificados como default | Menos clientes classificados como default |
| Recall do default **sobe** (pega mais calotes) | Recall do default **cai** |
| Mais bons clientes negados (mais FP) | Mais maus clientes aprovados (mais FN) |
| Carteira menor e mais segura | Carteira maior e mais arriscada |

O notebook 02 traça um gráfico com o recall do default, o recall dos adimplentes e a acurácia para limiares de 0,2 a 0,65. As curvas se cruzam: não existe limiar que maximize tudo ao mesmo tempo. A escolha depende do custo de cada erro.

### 5.7 Colocando dinheiro na conta

Continuando o exemplo da seção 5.2, suponha empréstimos de R$ 10.000, LGD de 45% e que um bom cliente gera R$ 1.200 de lucro (juros de 12% no ano).

```
Custo dos falsos negativos = 60 × 10.000 × 0,45 = R$ 270.000   (calotes aprovados)
Custo dos falsos positivos = 110 × 1.200       = R$ 132.000   (lucro perdido)
Custo total dos erros                          = R$ 402.000
```

Agora imagine um limiar mais rigoroso que reduz o FN para 40 e aumenta o FP para 180:

```
FN: 40 × 4.500 = R$ 180.000
FP: 180 × 1.200 = R$ 216.000
Total = R$ 396.000
```

O custo total caiu um pouco, mesmo negando muito mais gente. É assim que o limiar deve ser escolhido: **minimizando o custo total, não maximizando a acurácia**. O notebook 02 faz um cálculo parecido para estimar a perda causada pelos inadimplentes que o modelo deixou passar.

### 5.8 A curva ROC

As métricas anteriores dependem de um limiar específico. A **curva ROC** (*Receiver Operating Characteristic*) mostra o desempenho do modelo **em todos os limiares ao mesmo tempo**.

Para cada limiar possível, calculam-se dois números:

- **Taxa de verdadeiros positivos (TPR):** o recall do default, no eixo vertical.
- **Taxa de falsos positivos (FPR):** a fração de bons clientes negados, ou seja, `FP / (FP + VN)`, no eixo horizontal.

Com limiar 1 (ninguém é negado), os dois são zero: ponto (0, 0). Com limiar 0 (todos são negados), os dois são 1: ponto (1, 1). A curva liga esses extremos passando por todos os limiares intermediários.

- Um modelo **sem poder nenhum** (sorteio) fica na diagonal.
- Um modelo **bom** se curva em direção ao canto superior esquerdo: pega muitos inadimplentes negando poucos bons clientes.
- Um modelo **perfeito** passaria pelo ponto (0, 1).

### 5.9 AUC e Gini

A **AUC** (*Area Under the Curve*) é a área sob a curva ROC. Vai de 0,5 (sorteio) a 1,0 (perfeito).

A AUC tem uma interpretação muito útil: **é a probabilidade de que, sorteando um inadimplente e um adimplente ao acaso, o modelo dê PD maior ao inadimplente.** Uma AUC de 0,87 significa que, em 87% desses pares, o modelo ordena corretamente quem é mais arriscado.

No mercado de crédito, é comum usar o **Gini**, que é apenas uma mudança de escala:

```
Gini = 2 × AUC − 1
```

| AUC | Gini | Leitura usual em crédito de varejo |
|---|---|---|
| 0,50 | 0,00 | Sem poder de discriminação |
| 0,65 | 0,30 | Fraco |
| 0,70 | 0,40 | Aceitável |
| 0,80 | 0,60 | Bom |
| 0,85 | 0,70 | Muito bom |
| Acima de 0,90 | Acima de 0,80 | Excelente ou suspeito: verificar vazamento |

No curso, a regressão logística completa atinge **AUC de 0,868 (Gini de 0,737)** na base de teste.

> **Atenção:** a AUC mede se o modelo **ordena** bem os clientes, não se a PD está no nível certo. Um modelo que dá 30% para todos os maus e 20% para todos os bons tem AUC perfeita de 1,0, mas PDs completamente erradas. O nível correto da PD é medido pela **calibração** (capítulo 7).

### Resumo do capítulo

- O limiar transforma PD em decisão e é uma escolha de negócio.
- A matriz de confusão separa os dois erros: negar um bom (FP) e aprovar um mau (FN, o mais caro).
- Precisão, recall e especificidade medem aspectos diferentes; a acurácia engana com classes desbalanceadas.
- O limiar ideal minimiza o custo total dos erros.
- A curva ROC mostra o desempenho em todos os limiares; a AUC resume a capacidade de ordenar. Gini = 2 × AUC − 1.

### Teste seu conhecimento

1. Em 2.000 clientes há 300 inadimplentes. O modelo aponta 400 como default, dos quais 210 são de fato inadimplentes. Monte a matriz de confusão e calcule precisão, recall e acurácia.
2. Qual seria a acurácia do modelo "aprova todos" nessa mesma base?
3. Um modelo tem AUC de 0,75. Qual é o Gini? Interprete a AUC em palavras.
4. Por que baixar o limiar aumenta o recall do default?

## 6. Árvores de decisão e gradient boosting (XGBoost)

> Prática: notebook `03_gradient_boosting_xgboost.ipynb`

**Neste capítulo você vai aprender:** como funciona uma árvore de decisão, por que árvores isoladas são instáveis, a diferença entre bagging e boosting, como o XGBoost aprende corrigindo os próprios erros, quais hiperparâmetros importam, como validar com validação cruzada e como lidar com classes desbalanceadas.

### 6.1 A árvore de decisão

Uma árvore de decisão faz o que um analista de crédito experiente faria: **uma sequência de perguntas simples**, cada uma dividindo os clientes em grupos.

Um exemplo simplificado:

```
O empréstimo compromete mais de 30% da renda?
├── Sim → A nota é D ou pior?
│         ├── Sim → PD = 68%
│         └── Não → PD = 35%
└── Não → O cliente aluga a moradia?
          ├── Sim → PD = 19%
          └── Não → PD = 8%
```

Cada pergunta é um **nó**, e cada resultado final é uma **folha**. A PD de cada folha é simplesmente a taxa de default dos clientes de treino que chegaram até ela.

**Como a árvore escolhe as perguntas?** Em cada nó, o algoritmo testa todas as variáveis e todos os cortes possíveis e escolhe a pergunta que **melhor separa** bons e maus, isto é, a que gera grupos mais "puros" (com taxas de default bem diferentes entre si). As medidas de pureza mais comuns são o índice de Gini (não confundir com o Gini do capítulo 5), a entropia e o log-loss.

**Vantagens da árvore:**

- Captura **não linearidades**: o salto de risco quando o comprometimento passa de 30%.
- Captura **interações**: aluguel pesa mais para quem tem nota ruim.
- Não exige padronização nem one-hot complexo, e lida bem com outliers.
- Uma árvore pequena é fácil de explicar.

**O problema:** uma árvore profunda continua dividindo até cada folha ter pouquíssimos clientes. Ela passa a **decorar** o treino, incluindo o ruído (*overfitting*), e muda muito se os dados mudarem um pouco. Uma árvore sozinha é instável.

### 6.2 Combinando muitas árvores: bagging e boosting

A solução é combinar muitas árvores num **ensemble** (conjunto). Há duas estratégias principais:

| | Bagging (ex.: Random Forest) | Boosting (ex.: XGBoost) |
|---|---|---|
| Como as árvores são criadas | Independentes, em paralelo | Em sequência, uma depois da outra |
| O que cada árvore vê | Uma amostra sorteada dos dados | Os erros das árvores anteriores |
| Tipo de árvore | Profundas | Rasas |
| Como combina | Média das previsões | Soma das correções |
| O que reduz | A instabilidade (variância) | O erro sistemático (viés) |

**Analogia:** o bagging é como perguntar a mesma coisa a 500 especialistas independentes e tirar a média. O boosting é como um aluno que faz uma prova, corrige os erros, faz outra focando no que errou, corrige de novo, e assim por diante.

### 6.3 Como o gradient boosting aprende

O gradient boosting constrói o modelo em etapas:

1. Começa com uma previsão simples para todos, por exemplo a taxa média de default (22%).
2. Calcula o **erro** de cada cliente (a diferença entre o real e o previsto).
3. Treina uma árvore pequena para **prever esses erros**.
4. Soma a previsão dessa árvore à anterior, multiplicada por um fator pequeno, a **taxa de aprendizado** (*learning rate*).
5. Recalcula os erros e repete, centenas de vezes.

**Exemplo com um cliente.** Um cliente que deu default (valor real 1) começa com previsão de 0,22. O erro é 0,78. A primeira árvore percebe que clientes parecidos com ele erram para cima e sugere uma correção de +0,5. Com taxa de aprendizado de 0,1, a previsão vai para 0,22 + 0,1 × 0,5 = 0,27. A segunda árvore corrige mais um pouco, e assim sucessivamente. (Na prática, o XGBoost faz essas contas na escala do log-odds e usa os gradientes do log-loss, daí o nome *gradient* boosting, mas a ideia é a mesma.)

Por que corrigir aos poucos, com uma taxa de aprendizado pequena? Porque passos grandes fazem o modelo se ajustar demais ao ruído. Passos pequenos, com mais árvores, generalizam melhor.

### 6.4 O XGBoost

O **XGBoost** (*eXtreme Gradient Boosting*) é uma implementação de gradient boosting famosa por ser rápida e precisa. Ele acrescenta:

- **Regularização** dos pesos das folhas, que evita correções exageradas.
- **Tratamento automático de faltantes:** em cada divisão, aprende para qual lado mandar quem não tem o dado.
- **Processamento paralelo** e técnicas para lidar com bases grandes.

Alternativas com a mesma ideia: **LightGBM** (Microsoft) e **CatBoost** (Yandex, com bom tratamento de variáveis categóricas).

```python
import xgboost as xgb
clf_gbt = xgb.XGBClassifier(eval_metric="logloss", random_state=123)
clf_gbt.fit(X_train, y_train)
pd_gbt = clf_gbt.predict_proba(X_test)[:, 1]
```

**Resultado no curso:** com as configurações padrão, o XGBoost atinge **AUC de 0,874**, contra 0,868 da logística com as mesmas variáveis. Com hiperparâmetros ajustados, a validação cruzada chega a **0,889**. O ganho vem justamente das não linearidades e interações que existem na base.

### 6.5 Os hiperparâmetros mais importantes

**Hiperparâmetros** são as configurações que você define antes do treino (diferente dos parâmetros, que o modelo aprende sozinho).

| Hiperparâmetro | O que controla | Efeito de aumentar | Valores comuns |
|---|---|---|---|
| `n_estimators` | Número de árvores | Mais ajuste, mais risco de overfitting | 100 a 2.000 |
| `learning_rate` | Tamanho de cada correção | Aprende mais rápido, mas generaliza pior | 0,01 a 0,3 |
| `max_depth` | Profundidade de cada árvore | Interações mais complexas, mais overfitting | 3 a 8 |
| `subsample` | Fração das linhas usada por árvore | Menos aleatoriedade (valores menores regularizam) | 0,6 a 1,0 |
| `colsample_bytree` | Fração das colunas usada por árvore | Idem | 0,6 a 1,0 |
| `min_child_weight` | Tamanho mínimo de uma folha | Valores maiores evitam folhas com poucos clientes | 1 a 10 |
| `reg_lambda`, `gamma` | Força da regularização | Modelo mais conservador | Depende da base |
| `scale_pos_weight` | Peso extra para a classe default | Mais atenção aos inadimplentes | nº de bons ÷ nº de maus |

**Regra prática:** `learning_rate` e `n_estimators` andam juntos. Taxa menor exige mais árvores. O jeito mais seguro de escolher o número de árvores é o **early stopping** (seção 6.7).

### 6.6 Importância das variáveis e explicabilidade

Um modelo com centenas de árvores não pode ser lido diretamente. Para entender o que ele aprendeu, há três ferramentas:

**Importância das variáveis**, calculada pelo próprio XGBoost:

- **weight:** quantas vezes a variável foi usada em alguma divisão.
- **gain:** quanto, em média, as divisões com a variável melhoraram o modelo. Geralmente é a mais informativa.
- **cover:** quantos clientes foram afetados por essas divisões.

No curso, as variáveis de maior ganho incluem o comprometimento de renda, a nota do empréstimo e a moradia, coerentes com a análise exploratória.

**Seleção de variáveis:** o notebook compara modelos com 6, 11 e todas as colunas. Com 6 colunas, a AUC é 0,869; com todas, 0,874. Um modelo menor, quase tão bom, é mais barato de manter, mais estável e mais fácil de explicar. Em empresas, isso costuma pesar a favor do modelo menor.

**SHAP:** técnica que decompõe **cada previsão individual** na contribuição de cada variável. Por exemplo: "a PD deste cliente é 40%; a média é 22%; o comprometimento de renda acrescentou 12 pontos, a nota acrescentou 8 e a renda alta tirou 2". Isso é essencial para explicar uma negativa ao cliente, como exigem o Código de Defesa do Consumidor e a LGPD.

### 6.7 Validação cruzada e early stopping

**O problema de uma única divisão.** Ao dividir treino e teste uma vez só, o resultado depende da sorte do sorteio. Para uma avaliação mais confiável, usa-se a **validação cruzada k-fold**:

1. Divide-se o treino em k partes iguais (por exemplo, 5).
2. Treina-se com 4 partes e avalia-se na quinta.
3. Repete-se 5 vezes, cada vez deixando uma parte diferente de fora.
4. O resultado é a média e o desvio das 5 avaliações.

No curso, a validação cruzada em 4 partes do XGBoost dá AUCs entre 0,881 e 0,895, com **média de 0,889**. A pequena variação entre as partes mostra que o modelo é estável.

**Early stopping:** com `xgb.cv`, acompanha-se a métrica de validação a cada árvore adicionada. Enquanto ela melhora, o modelo está aprendendo padrões reais. Quando para de melhorar por um certo número de rodadas (`early_stopping_rounds`), o treino é interrompido: a partir dali, as novas árvores só decorariam ruído.

**Como reconhecer o overfitting** no gráfico do notebook: a AUC de treino continua subindo enquanto a de validação estaciona. A distância crescente entre as duas curvas é o sinal.

### 6.8 Classes desbalanceadas

Com 22% de inadimplentes, o modelo vê quase quatro vezes mais exemplos de bons clientes e tende a "prestar menos atenção" aos maus. Há quatro formas de lidar com isso, da mais simples à mais elaborada:

1. **Ajustar o limiar** (capítulo 5). Muitas vezes é suficiente.
2. **Dar mais peso aos inadimplentes:** `scale_pos_weight` no XGBoost ou `class_weight="balanced"` no scikit-learn. Errar um inadimplente passa a "doer" mais no treinamento.
3. **Undersampling:** sortear só uma parte dos adimplentes do treino, até igualar o número de inadimplentes.
4. **Oversampling ou SMOTE:** duplicar ou criar exemplos sintéticos de inadimplentes.

**O que o notebook mostra.** Com undersampling, o recall do default no limiar de 0,5 sobe bastante (o modelo passa a apontar mais clientes como risco), mas a precisão cai. E há um efeito colateral importante: a **PD média prevista** sobe muito acima da taxa real de 22%, porque o modelo treinou numa base com 50% de inadimplentes.

> **Duas regras de ouro:** (1) nunca balanceie a base de **teste**, que precisa refletir a realidade; (2) se você balanceou o treino, as PDs ficaram distorcidas e precisam ser **recalibradas** antes de serem usadas em preço, provisão ou perda esperada (capítulo 7).

### 6.9 Logística ou XGBoost?

| Critério | Regressão logística | XGBoost |
|---|---|---|
| Poder de discriminação | Bom | Geralmente maior |
| Interpretabilidade | Alta: cada variável tem um coeficiente | Média: exige SHAP e gráficos de dependência |
| Calibração | Boa por construção | Costuma precisar de ajuste |
| Preparação de variáveis | Exige faixas, transformações, one-hot | Menos exigente |
| Estabilidade no tempo | Alta | Boa, se bem regularizado |
| Aceitação regulatória | Ampla e consolidada | Crescente, com mais exigência de documentação |
| Implantação | Uma fórmula simples | Exige o modelo completo ou um serviço |

Na prática, muitas instituições usam os dois: a logística como modelo **campeão** (*champion*), em produção, e o XGBoost como **desafiante** (*challenger*), para medir quanto se ganharia mudando. Outra estratégia comum é usar o XGBoost para **descobrir** interações e cortes importantes, e depois incorporá-los ao scorecard logístico.

### Resumo do capítulo

- Árvores fazem perguntas em sequência e capturam não linearidades e interações, mas sozinhas são instáveis.
- O gradient boosting soma centenas de árvores rasas, cada uma corrigindo os erros das anteriores.
- No curso, o XGBoost supera a logística em AUC (0,874 a 0,889 contra 0,868).
- Validação cruzada e early stopping controlam o overfitting.
- Balancear as classes aumenta o recall, mas distorce a PD, que precisa ser recalibrada.

### Teste seu conhecimento

1. Explique com suas palavras a diferença entre bagging e boosting.
2. Por que uma taxa de aprendizado menor costuma exigir mais árvores?
3. No gráfico de validação cruzada, a AUC de treino está em 0,97 e a de validação em 0,88, e a distância só aumenta. O que está acontecendo e o que fazer?
4. Depois de treinar com undersampling, a PD média prevista ficou em 40%, mas a taxa real é 22%. Isso é um problema? Por quê?

## 7. Calibração e comparação de modelos

> Prática: notebook `04_avaliacao_e_implementacao.ipynb`, seções 4.1 e 4.2

**Neste capítulo você vai aprender:** a diferença entre discriminação e calibração, como ler uma curva de calibração, o que é o Brier score, como recalibrar um modelo e como comparar modelos de forma justa.

### 7.1 Duas qualidades diferentes

Um modelo de PD precisa ser bom em duas coisas distintas:

| Qualidade | Pergunta | Exemplo de falha | Como medir |
|---|---|---|---|
| **Discriminação** | O modelo coloca os clientes na ordem certa de risco? | Dar PD menor a quem dá default do que a quem paga | AUC, Gini, KS |
| **Calibração** | A PD prevista corresponde à taxa real de default? | Prever 10% para um grupo em que 25% dão default | Curva de calibração, Brier score |

**Uma analogia.** Pense numa balança que sempre marca 2 kg a mais. Ela **ordena** os objetos perfeitamente (o mais pesado sempre aparece como mais pesado), mas os **valores** estão errados. Um modelo pode ter AUC excelente e, ainda assim, PDs fora do nível certo.

**Quando cada qualidade importa?**

- Para **aprovar ou negar** usando uma taxa de aceitação (capítulo 8), a ordenação é o que mais importa.
- Para **precificar**, **provisionar** e calcular **capital**, a PD precisa estar no nível certo. Uma PD subestimada significa cobrar juros insuficientes e reservar menos dinheiro do que o necessário.

### 7.2 A curva de calibração

Para verificar a calibração:

1. Ordenam-se os clientes do teste pela PD prevista.
2. Dividem-se em faixas, por exemplo 10.
3. Em cada faixa, comparam-se a **PD média prevista** e a **taxa real de default**.
4. Plota-se um ponto por faixa: previsto no eixo horizontal, real no vertical.

```python
from sklearn.calibration import calibration_curve
fracao_real, pd_media = calibration_curve(y_test, prob_default, n_bins=10)
```

**Como ler o gráfico:**

- Pontos **sobre a diagonal**: modelo bem calibrado.
- Pontos **abaixo da diagonal**: o modelo **superestima** o risco (prevê 30%, acontecem 20%). Conservador, mas faz perder negócios.
- Pontos **acima da diagonal**: o modelo **subestima** o risco (prevê 10%, acontecem 18%). É o caso mais perigoso: preço e provisão insuficientes.

**Exemplo:** numa faixa de clientes com PD média prevista de 12%, a taxa real foi de 12,5%. Ótimo. Em outra, com PD prevista de 35%, a taxa real foi de 48%. Nessa faixa, o modelo está subestimando o risco de forma relevante.

### 7.3 O Brier score

O **Brier score** resume a calibração (e também a discriminação) num único número: é a média do erro ao quadrado entre a PD prevista e o resultado real (0 ou 1).

```
Brier = média de (PD prevista − resultado real)²
```

**Exemplo com três clientes:**

| Cliente | PD prevista | Real | Erro² |
|---|---|---|---|
| 1 | 0,20 | 1 (default) | (0,20 − 1)² = 0,64 |
| 2 | 0,10 | 0 (pagou) | (0,10 − 0)² = 0,01 |
| 3 | 0,70 | 1 (default) | (0,70 − 1)² = 0,09 |

```
Brier = (0,64 + 0,01 + 0,09) / 3 = 0,247
```

Quanto **menor**, melhor. No curso, o Brier da regressão logística é **0,107** e o do XGBoost é **0,100**: o XGBoost está ligeiramente melhor também nesse critério.

### 7.4 Recalibração

Quando um modelo ordena bem mas está descalibrado, não é preciso jogá-lo fora: **recalibra-se** a saída dele. Os métodos mais usados:

- **Platt scaling** (`method="sigmoid"`): ajusta uma pequena regressão logística que recebe a PD do modelo e devolve uma PD corrigida. Funciona bem quando a distorção tem formato de "S".
- **Regressão isotônica** (`method="isotonic"`): ajusta uma curva em degraus, sempre crescente, sem supor nenhum formato. É mais flexível, mas precisa de mais dados para não sobreajustar.
- **Ajuste de intercepto:** quando o problema é só o nível médio (por exemplo, a taxa de default da população mudou, ou o treino foi balanceado), basta deslocar o log-odds de todos os clientes por uma constante.

No scikit-learn, a classe `CalibratedClassifierCV` faz isso usando validação cruzada:

```python
from sklearn.calibration import CalibratedClassifierCV
modelo_cal = CalibratedClassifierCV(modelo_base, method="isotonic", cv=3)
modelo_cal.fit(X_train, y_train)
```

**O que o notebook mostra.** Um XGBoost treinado com `scale_pos_weight` (peso extra para os inadimplentes) produz PDs infladas: a curva fica bem abaixo da diagonal e a PD média é muito maior que a taxa real. Depois da regressão isotônica, a curva volta para perto da diagonal e a PD média se aproxima dos 22% observados.

> **Importante:** a recalibração **não muda a ordem** dos clientes (é sempre uma transformação crescente). Por isso, a AUC praticamente não se altera. O que muda é o nível das PDs.

### 7.5 Comparando modelos de forma justa

Para decidir entre a logística e o XGBoost, a comparação precisa ser feita:

- Na **mesma base de teste**, que nenhum dos modelos viu no treino.
- Com **várias métricas**: AUC/Gini (ordenação), Brier e curva de calibração (nível), recall no limiar de negócio e, sobretudo, **impacto financeiro** (capítulo 8).
- Considerando **critérios não estatísticos**: interpretabilidade, estabilidade, facilidade de implantação, exigências regulatórias.

No notebook 04, as duas curvas ROC aparecem no mesmo gráfico. A do XGBoost fica ligeiramente acima da curva da logística em quase toda a extensão, o que se reflete na AUC maior.

### Resumo do capítulo

- Discriminação (ordenar) e calibração (acertar o nível da PD) são qualidades diferentes.
- A curva de calibração compara PD prevista e taxa real por faixa; acima da diagonal, o modelo subestima o risco.
- O Brier score mede o erro quadrático médio das probabilidades: quanto menor, melhor.
- Modelos descalibrados podem ser corrigidos com Platt, regressão isotônica ou ajuste de intercepto, sem perder AUC.

### Teste seu conhecimento

1. Um modelo tem AUC de 0,85, mas, na faixa de clientes com PD prevista de 5%, a taxa real de default foi de 12%. O modelo é bom? Para que uso ele seria perigoso?
2. Calcule o Brier score para dois clientes: um com PD de 0,30 que deu default e outro com PD de 0,05 que pagou.
3. Por que a recalibração não altera a AUC?

## 8. Da PD à política de crédito

> Prática: notebook `04_avaliacao_e_implementacao.ipynb`, seções 4.3 a 4.6

**Neste capítulo você vai aprender:** como uma instituição transforma PDs em regras de aprovação, o que são taxa de aceitação e bad rate, como montar e ler uma tabela de estratégias e como calcular a perda esperada de uma carteira.

Até aqui, o trabalho foi estatístico. Agora entramos na parte que mais interessa à diretoria: **quantos clientes aprovar, com que risco e com que resultado financeiro.**

### 8.1 A taxa de aceitação

Na prática, a área de negócio raramente pergunta "qual o limiar de PD?". A pergunta costuma ser: **"que porcentagem dos pedidos vamos aprovar?"**. Essa é a **taxa de aceitação**.

A lógica é ordenar todos os pedidos pela PD e aprovar os de menor risco até atingir a porcentagem desejada. O limiar é, portanto, o **quantil** da distribuição de PD:

```python
limiar = np.quantile(prob_default, 0.85)   # aprova os 85% de menor PD
aprovado = prob_default <= limiar
```

**Exemplo:** se 85% dos clientes têm PD abaixo de 0,59, o limiar para aceitar 85% é 0,59. No curso, com o XGBoost, é exatamente esse o valor: **limiar de 0,591** para aceitar 85% dos 11.763 pedidos da base de teste, ou seja, 9.998 aprovados.

### 8.2 A bad rate

A **bad rate** é a taxa de default **entre os aprovados**:

```
Bad rate = inadimplentes aprovados / total de aprovados
```

**Exemplo:** de 10.000 pedidos, aprovam-se 8.000. Desses, 600 dão default. A bad rate é 600 / 8.000 = **7,5%**.

Sem modelo, aprovando todo mundo, a bad rate seria a própria taxa de default da população. Com um bom modelo, os inadimplentes se concentram entre os negados, e a bad rate dos aprovados cai.

**No curso:**

- Aprovando todos: bad rate de **22,1%**.
- Aprovando 85% com o XGBoost: bad rate de **12,2%**.

Ou seja, negando só 15% dos pedidos, a inadimplência da carteira cai quase pela metade. Isso mostra o valor de um modelo que **ordena** bem.

### 8.3 A tabela de estratégias

A **tabela de estratégias** mostra, para cada taxa de aceitação possível, o limiar, a bad rate, o volume aprovado e o valor estimado da carteira. É a principal ferramenta para o **comitê de crédito** escolher o ponto de corte.

Trecho da tabela gerada no notebook 04 (base de teste, XGBoost):

| Aceitação | Limiar de PD | Bad rate | Aprovados | Valor (juros e LGD) |
|---|---|---|---|---|
| 100% | 0,999 | 22,1% | 11.763 | −R$ 5,76 milhões |
| 95% | 0,909 | 18,3% | 11.175 | −R$ 1,77 milhão |
| 90% | 0,760 | 14,8% | 10.586 | R$ 1,21 milhão |
| 85% | 0,591 | 12,2% | 9.998 | R$ 2,75 milhões |
| 80% | 0,428 | 9,8% | 9.410 | R$ 3,80 milhões |
| 75% | 0,279 | 8,1% | 8.822 | R$ 4,34 milhões |
| **70%** | **0,188** | **7,0%** | **8.234** | **R$ 4,41 milhões** |
| 65% | 0,141 | 6,2% | 7.646 | R$ 4,37 milhões |
| 60% | 0,114 | 5,5% | 7.058 | R$ 4,18 milhões |
| 50% | 0,078 | 4,4% | 5.886 | R$ 3,64 milhões |

**Como ler esta tabela:**

1. Quanto **menor** a aceitação, **menor** a bad rate: a carteira fica mais segura.
2. Mas o **volume** também cai, e com ele os juros recebidos.
3. O **valor** da carteira primeiro sobe (estamos cortando os piores clientes, que davam prejuízo) e depois desce (estamos cortando bons clientes, que davam lucro).
4. O **ponto ótimo** está onde o valor é máximo: neste exemplo, **aceitar cerca de 70%**, com bad rate de 7%.
5. Aprovar todo mundo daria **prejuízo** de R$ 5,8 milhões; aprovar 70% gera lucro de R$ 4,4 milhões. A diferença, de mais de R$ 10 milhões, é o valor que o modelo entrega.

### 8.4 Como o valor é calculado

O notebook calcula o valor de duas formas, e entender a diferença é importante.

**Forma simplificada**, comum em material didático:

```
Valor = aprovados × (1 − bad rate) × valor médio − aprovados × bad rate × valor médio
```

Ela trata cada bom cliente como se gerasse um **ganho igual ao valor emprestado** e cada mau como uma perda do valor inteiro. Isso exagera muito o ganho: o banco não ganha R$ 10.000 quando um cliente paga um empréstimo de R$ 10.000; ele ganha os **juros**. Por essa conta, o ótimo ficaria em 90% de aceitação, bem mais agressivo.

**Forma mais realista:**

```
Valor = soma dos juros pagos pelos bons − soma de (LGD × valor emprestado) dos maus
```

**Exemplo com um par de clientes.** Um bom cliente pegou R$ 10.000 a 12% ao ano: gera R$ 1.200. Um mau cliente pegou R$ 10.000, com LGD de 45%: gera perda de R$ 4.500. Para compensar um único mau, são necessários quase quatro bons (4.500 / 1.200 = 3,75). Isso explica por que a bad rate precisa ser bem baixa para a carteira dar lucro.

Num modelo de negócio completo, entrariam ainda o **custo de captação** (quanto o banco paga pelo dinheiro), os **custos operacionais**, os **impostos** e o **custo de capital**.

> **Dica para entrevistas:** se perguntarem como escolher o ponto de corte, responda que ele deve maximizar o **resultado econômico** da carteira (receita de juros menos perdas e custos), respeitando o **apetite de risco** da instituição (por exemplo, uma bad rate máxima aceitável). Mostre que você entende que não se trata de maximizar a acurácia.

### 8.5 A perda esperada da carteira

Com a PD de cada cliente, calcula-se a perda esperada de cada operação e, somando, a da carteira:

```python
LGD = 0.45
perda_esperada = prob_default * LGD * loan_amnt    # por cliente
perda_total = perda_esperada.sum()                 # da carteira
```

**Por que LGD de 45%?** É a referência que o Acordo de Basileia usa, na abordagem IRB básica, para exposições sem garantia. Em uma instituição real, a LGD viria de um modelo próprio, estimado com o histórico de recuperações.

**Resultados do notebook 04 (base de teste):**

| Cálculo | Valor |
|---|---|
| Perda esperada com o XGBoost, aprovando todos | R$ 14,24 milhões |
| Perda esperada com a logística, aprovando todos | R$ 14,26 milhões |
| Perda "realizada" (defaults reais × 45% × valor) | R$ 14,57 milhões |
| Perda esperada só dos aprovados (aceitação de 85%) | R$ 4,75 milhões |

**Duas leituras importantes:**

1. A perda esperada calculada pelos modelos (R$ 14,2 milhões) ficou **próxima da perda que de fato ocorreu** (R$ 14,6 milhões). Isso é sinal de **boa calibração**: as PDs estão no nível certo na média.
2. Aprovando 85%, a perda esperada cai para R$ 4,75 milhões, uma **redução de 67%**, negando apenas 15% dos pedidos. Os pedidos negados concentravam a maior parte do risco.

### Resumo do capítulo

- A taxa de aceitação define quantos pedidos aprovar; o limiar é o quantil correspondente da PD.
- A bad rate é a inadimplência entre os aprovados; no curso, cai de 22,1% para 12,2% aprovando 85%.
- A tabela de estratégias mostra o equilíbrio entre volume, risco e valor; o ótimo do exemplo está em cerca de 70% de aceitação.
- O valor deve considerar juros dos bons e perdas (LGD) dos maus, e não o valor emprestado inteiro.
- A perda esperada da carteira é a soma de PD × LGD × EAD; comparada com a perda real, indica se o modelo está calibrado.

### Teste seu conhecimento

1. De 5.000 pedidos, aprovam-se 4.000, dos quais 320 dão default. Qual a bad rate?
2. Pela tabela de estratégias do capítulo, por que aprovar 100% dos pedidos dá prejuízo?
3. Por que a forma simplificada de calcular o valor leva a uma política de aprovação mais agressiva?
4. Uma carteira tem 500 clientes com PD de 6%, 300 com PD de 15% e 200 com PD de 30%. Todos pegaram R$ 5.000 e a LGD é de 50%. Qual a perda esperada total?

## 9. Scorecards: WoE, IV e pontuação

> Prática: notebook `05_bonus_scorecard_e_validacao.ipynb`, seções 5.1 a 5.3

**Neste capítulo você vai aprender:** o que é um scorecard de crédito, como dividir variáveis em faixas, o que são Weight of Evidence (WoE) e Information Value (IV), como usá-los para escolher variáveis e como converter uma PD em uma pontuação de 300 a 900 pontos.

### 9.1 O que é um scorecard

O **score de crédito** que todo brasileiro conhece (como o da Serasa, de 0 a 1.000) é o resultado de um **scorecard**: uma tabela que atribui **pontos** a cada faixa de cada característica do cliente. Somando os pontos, obtém-se o score.

**Exemplo ilustrativo:**

| Característica | Faixa | Pontos |
|---|---|---|
| Comprometimento de renda | Até 10% | 100 |
| | De 10% a 22% | 85 |
| | De 22% a 28% | 72 |
| | Acima de 28% | 20 |
| Nota do empréstimo | A | 100 |
| | B | 81 |
| | C | 66 |
| | D ou pior | 25 |
| Moradia | Própria | 110 |
| | Financiada | 90 |
| | Aluga | 60 |

Um cliente com comprometimento de 15%, nota B e casa própria soma 85 + 81 + 110 = 276 pontos nessas três características.

**Por que os scorecards são tão usados?**

- **Transparência:** qualquer analista entende por que um cliente teve aquele score.
- **Explicação ao cliente:** é fácil dizer "seu score foi afetado principalmente pelo comprometimento de renda".
- **Implantação simples:** uma tabela de pontos funciona em qualquer sistema.
- **Aceitação regulatória** e de auditoria.
- Por trás da tabela existe uma **regressão logística**, com todas as suas boas propriedades.

### 9.2 Dividindo variáveis em faixas (binning)

O primeiro passo é dividir cada variável numérica em **faixas**, também chamadas de *bins* ou classes. No notebook, as faixas iniciais são os **decis** do treino: dez faixas com aproximadamente o mesmo número de clientes.

**Por que usar faixas?**

- Capturam **não linearidades**: se o risco dá um salto acima de 28% de comprometimento, uma faixa separada capta esse salto, algo que um coeficiente linear não faz.
- Tratam **outliers** (uma renda de R$ 2 milhões simplesmente cai na última faixa).
- Tratam **faltantes** (podem virar uma faixa própria).
- Deixam o modelo mais **estável** e **explicável**.

**Boas práticas para as faixas:**

1. Cada faixa deve ter um volume mínimo, em geral pelo menos 5% dos clientes.
2. Cada faixa deve ter bons **e** maus suficientes.
3. O risco deve ser, sempre que possível, **monotônico**: crescer ou decrescer de forma consistente de uma faixa para a outra.
4. Faixas vizinhas com risco parecido devem ser **unidas**. Esse ajuste fino é chamado de *coarse classing*.

### 9.3 Weight of Evidence (WoE)

O **WoE** mede o quanto uma faixa é melhor ou pior do que a média, em termos de bons e maus:

```
WoE = ln( % dos bons que estão na faixa / % dos maus que estão na faixa )
```

**Exemplo passo a passo.** Uma base tem 8.000 bons e 2.000 maus. Na faixa "comprometimento acima de 28%" estão 300 bons e 150 maus.

```
% dos bons na faixa = 300 / 8.000 = 3,75%
% dos maus na faixa = 150 / 2.000 = 7,50%
WoE = ln(3,75 / 7,50) = ln(0,5) = −0,693
```

O WoE é **negativo**: a faixa tem proporcionalmente mais maus do que bons, ou seja, é **mais arriscada** que a média.

Agora a faixa "comprometimento até 10%", com 2.400 bons e 200 maus:

```
% dos bons = 2.400 / 8.000 = 30%
% dos maus = 200 / 2.000 = 10%
WoE = ln(30 / 10) = ln(3) = +1,099
```

WoE **positivo**: faixa **menos arriscada** que a média.

**Resumo da leitura:** WoE positivo indica faixa melhor que a média; negativo, pior; zero, igual à média.

**Por que o WoE combina tão bem com a regressão logística?** Porque o WoE está na mesma escala do log-odds. Ao substituir cada valor original pelo WoE da sua faixa, a relação entre a variável e o log-odds do default passa a ser **linear por construção**, exatamente o que a logística supõe.

**Na base do curso**, o WoE da nota vai de +0,875 (nota A) a −1,895 (nota G), decrescendo de forma perfeitamente monotônica. Já o comprometimento de renda tem uma pequena inversão nas primeiras faixas (a faixa de 6% a 8% tem WoE menor que a de 8% a 10%). Num projeto real, essas duas faixas seriam **unidas** para preservar a monotonicidade, e as duas últimas faixas (acima de 28%) mostram o salto de risco, com WoE de −0,99 e −2,73.

### 9.4 Information Value (IV)

O **IV** mede o poder preditivo de uma variável inteira, somando a contribuição de todas as suas faixas:

```
IV = soma, em todas as faixas, de (% bons − % maus) × WoE
```

**Exemplo:** usando as duas faixas da seção anterior:

```
Faixa acima de 28%: (0,0375 − 0,075) × (−0,693) = 0,026
Faixa até 10%:      (0,30 − 0,10) × 1,099      = 0,220
```

Somando com as demais faixas, obtém-se o IV da variável. Repare que cada parcela é sempre positiva: as faixas que mais diferem da média são as que mais contribuem.

**Como interpretar o IV:**

| IV | Poder preditivo | O que fazer |
|---|---|---|
| Menor que 0,02 | Inútil | Descartar |
| De 0,02 a 0,10 | Fraco | Considerar com cautela |
| De 0,10 a 0,30 | Médio | Boa candidata |
| De 0,30 a 0,50 | Forte | Ótima candidata |
| Acima de 0,50 | Suspeito | Investigar possível vazamento |

**Por que IV muito alto é suspeito?** Porque raramente uma única característica de concessão separa tão bem bons e maus. Quando isso acontece, frequentemente a variável carrega informação do futuro, como "dias de atraso atual" ou "foi enviado para cobrança".

No notebook, as variáveis selecionadas (IV de pelo menos 0,02) são: comprometimento de renda, renda, nota, taxa de juros, valor do empréstimo, moradia, default anterior e finalidade. Idade, tempo de emprego e tempo de histórico ficam de fora por terem IV muito baixo nesta base.

### 9.5 A regressão logística com WoE

Com as variáveis transformadas em WoE, treina-se uma regressão logística comum:

```python
X_train_woe = pd.DataFrame({c: aplicar_woe(train, c) for c in selecionadas})
lr_woe = LogisticRegression(max_iter=1000).fit(X_train_woe, y_train)
```

**Dois resultados importantes do notebook:**

1. Os coeficientes saem todos **negativos**. Está correto: como o WoE é maior para faixas boas, mais WoE significa menos risco. Um coeficiente positivo indicaria problema (geralmente variáveis muito correlacionadas entre si).
2. A **AUC sobe para 0,887**, bem acima dos 0,868 da logística com variáveis brutas e no mesmo nível do XGBoost ajustado. As faixas de WoE capturaram os saltos de risco que a logística simples não via. Por isso os scorecards continuam competitivos no mercado, mesmo com o avanço do machine learning.

### 9.6 Convertendo PD em pontos

O último passo é transformar a PD numa pontuação. A convenção do mercado usa três parâmetros:

- **Score base:** a pontuação de referência, por exemplo **600 pontos**.
- **Odds base:** as odds de bom para mau nesse score, por exemplo **50 para 1** (50 bons para cada mau, ou seja, PD de cerca de 2%).
- **PDO** (*points to double the odds*): quantos pontos a mais são necessários para **dobrar** as odds de ser bom. Por exemplo, **20 pontos**.

As fórmulas:

```
Fator  = PDO / ln(2)
Offset = Score base − Fator × ln(Odds base)
Score  = Offset + Fator × ln(odds de ser bom)
```

**Exemplo completo.**

```
Fator  = 20 / ln(2) = 20 / 0,6931 = 28,85
Offset = 600 − 28,85 × ln(50) = 600 − 28,85 × 3,912 = 600 − 112,88 = 487,12
```

Cliente A, com **PD de 2%**: as odds de ser bom são 98 / 2 = 49.

```
Score = 487,12 + 28,85 × ln(49) = 487,12 + 28,85 × 3,892 = 487,12 + 112,29 = 599 pontos
```

Cliente B, com **PD de 10%**: odds = 90 / 10 = 9.

```
Score = 487,12 + 28,85 × ln(9) = 487,12 + 28,85 × 2,197 = 487,12 + 63,39 = 551 pontos
```

Cliente C, com **PD de 50%**: odds = 1.

```
Score = 487,12 + 28,85 × ln(1) = 487,12 + 0 = 487 pontos
```

**Verificando o PDO:** o cliente A tem odds de 49 e o B, de 9. Se um cliente tivesse odds de 98 (o dobro de A), teria 487,12 + 28,85 × ln(98) = 619 pontos: exatamente **20 pontos a mais** que A. É isso que o PDO garante.

**Pontos por faixa.** Como a logística é uma soma (intercepto mais coeficiente vezes WoE de cada variável), o score pode ser repartido entre as variáveis, gerando a tabela de pontos. No notebook, a nota A vale 100 pontos e a nota G, −8; o comprometimento até 6% vale 102 pontos e acima de 39%, −23. Somando os pontos das faixas de um cliente, chega-se exatamente ao score calculado pela fórmula.

### Resumo do capítulo

- Um scorecard atribui pontos a faixas de cada variável; por trás dele há uma regressão logística.
- WoE = ln(% bons / % maus) por faixa; positivo indica faixa melhor que a média.
- IV mede o poder preditivo da variável; acima de 0,5 é suspeito de vazamento.
- A logística com WoE atinge AUC de 0,887 no curso, no nível do XGBoost.
- Score = Offset + Fator × ln(odds de bom), com Fator = PDO / ln(2).

### Teste seu conhecimento

1. Numa base com 5.000 bons e 1.000 maus, uma faixa tem 1.000 bons e 100 maus. Calcule o WoE e interprete.
2. Uma variável tem IV de 0,72. O que você faria antes de usá-la no modelo?
3. Com score base de 600, odds base de 50 e PDO de 20, qual o score de um cliente com PD de 20%?
4. Por que um coeficiente positivo numa logística com WoE é um sinal de alerta?

## 10. Validação e monitoramento de modelos

> Prática: notebook `05_bonus_scorecard_e_validacao.ipynb`, seções 5.4 a 5.6

**Neste capítulo você vai aprender:** as métricas que bancos usam para validar modelos (KS, Gini, tabela de ordenação), como medir se a população mudou (PSI e CSI), o que é backtesting e como funciona o ciclo de vida de um modelo dentro de uma instituição.

Um modelo de crédito não termina quando é treinado. Antes de entrar em produção, ele passa por uma **validação** rigorosa; depois, é **monitorado** todos os meses. Muitas vagas de risco de crédito são justamente de validação e monitoramento.

### 10.1 A estatística KS

O **KS** (Kolmogorov-Smirnov) é provavelmente a métrica mais citada em bancos brasileiros. Ele mede a **maior distância** entre a distribuição acumulada dos scores dos maus e a dos bons.

**Como construir o KS, passo a passo:**

1. Ordene todos os clientes pelo score, do menor (mais arriscado) para o maior.
2. Percorrendo essa lista, calcule em cada ponto: que porcentagem de todos os maus já ficou para trás? E de todos os bons?
3. Em cada ponto, calcule a diferença entre as duas porcentagens.
4. O KS é a **maior diferença** encontrada.

**Exemplo:** no score de 520 pontos, já ficaram para trás 70% de todos os maus e 18% de todos os bons. A diferença é 52 pontos percentuais. Se essa for a maior diferença em toda a escala, o KS é **0,52**.

**Leitura intuitiva:** um bom modelo acumula os maus muito rápido nos scores baixos, enquanto os bons se acumulam devagar. Quanto mais as duas curvas se afastam, melhor o modelo separa os grupos.

| KS | Leitura usual em crédito de varejo |
|---|---|
| Abaixo de 0,20 | Fraco |
| De 0,20 a 0,30 | Aceitável |
| De 0,30 a 0,40 | Bom |
| De 0,40 a 0,50 | Muito bom |
| Acima de 0,50 | Excelente (verificar se não há vazamento) |

No curso, o scorecard com WoE tem **KS de 0,621** e **Gini de 0,774**. Valores tão altos são possíveis porque a base é sintética; em carteiras reais de concessão, KS entre 0,30 e 0,50 é o mais comum.

### 10.2 A tabela de ordenação

Outra verificação clássica: dividir os clientes em 10 grupos iguais pelo score (**decis**) e ver a taxa de default de cada um. Ela precisa **cair de forma consistente** à medida que o score sobe.

Resultado do notebook 05 (base de teste):

| Decil | Faixa de score | Clientes | Taxa de default |
|---|---|---|---|
| D1 (pior) | 319 a 465 | 1.177 | 86,0% |
| D2 | 465 a 500 | 1.176 | 53,1% |
| D3 | 500 a 523 | 1.176 | 31,1% |
| D4 | 523 a 539 | 1.176 | 17,9% |
| D5 | 539 a 552 | 1.178 | 10,0% |
| D6 | 552 a 563 | 1.175 | 7,9% |
| D7 | 563 a 577 | 1.176 | 5,5% |
| D8 | 577 a 591 | 1.176 | 2,7% |
| D9 | 591 a 607 | 1.178 | 2,5% |
| D10 (melhor) | 607 a 670 | 1.175 | 0,8% |

**Como ler:** a taxa de default cai de 86% no pior decil para menos de 1% no melhor, sem nenhuma inversão. Isso é uma **ordenação perfeita**. Se o D6 tivesse taxa maior que o D5, por exemplo, seria preciso investigar.

Essa tabela também é muito útil para o negócio: mostra que os 10% piores clientes concentram uma parte enorme dos defaults, e que negar apenas esse decil já melhora muito a carteira.

### 10.3 Estabilidade: o PSI

Um modelo é treinado com dados do passado e aplicado a clientes do presente. Se o perfil dos clientes mudar (uma nova campanha de marketing atraiu público mais jovem, uma crise reduziu a renda média, um novo canal de vendas foi aberto), o modelo pode perder qualidade.

O **PSI** (*Population Stability Index*) mede o quanto a distribuição do score mudou entre a base de desenvolvimento ("esperado") e a base atual ("atual"):

```
PSI = soma, em todas as faixas, de (% atual − % esperado) × ln(% atual / % esperado)
```

**Exemplo com três faixas de score:**

| Faixa | % esperado | % atual | (atual − esperado) × ln(atual / esperado) |
|---|---|---|---|
| Baixa | 30% | 20% | (0,20 − 0,30) × ln(0,667) = 0,0405 |
| Média | 40% | 40% | 0 |
| Alta | 30% | 40% | (0,40 − 0,30) × ln(1,333) = 0,0288 |
| **Total** | | | **PSI = 0,069** |

| PSI | Leitura | Ação |
|---|---|---|
| Abaixo de 0,10 | População estável | Nenhuma |
| De 0,10 a 0,25 | Mudança moderada | Investigar as causas |
| Acima de 0,25 | Mudança relevante | Avaliar recalibração ou novo desenvolvimento |

**No notebook:**

- PSI entre treino e teste: **0,002**. Esperado, porque são amostras sorteadas da mesma base.
- PSI entre o treino e uma "população nova" simulada (só clientes que alugam ou com juros acima de 14%): **0,49**. Mudança forte: o modelo estaria sendo aplicado a um público bem diferente daquele em que foi desenvolvido.

> **Atenção:** PSI alto não significa necessariamente que o modelo piorou. Significa que a **população** mudou. Pode ser que o modelo continue ordenando bem. O PSI é um **alarme** que pede investigação, não um veredito.

### 10.4 CSI: descobrindo qual variável mudou

O **CSI** (*Characteristic Stability Index*) é o mesmo cálculo do PSI, feito **variável por variável**. Quando o PSI do score acende o alarme, o CSI mostra qual característica mudou: renda, idade, finalidade... Isso ajuda a explicar a mudança para o negócio ("a campanha nas redes sociais trouxe muitos clientes jovens").

### 10.5 Backtesting e calibração ao longo do tempo

**Backtesting** é comparar, depois que o tempo passou, as PDs que o modelo previu com os defaults que de fato aconteceram. Por exemplo: os clientes aprovados em janeiro de 2025 tinham PD média prevista de 6%. Doze meses depois, 7,8% deram default. O modelo subestimou o risco dessa safra.

Para avaliar se a diferença é relevante, usam-se testes estatísticos como o **teste binomial**: dado o número de clientes e a PD prevista, quantos defaults seriam esperados, e a diferença observada está dentro da variação normal?

### 10.6 Validação fora do tempo

Além da validação com a base de teste, o validador exige uma amostra **fora do tempo** (*out-of-time*): empréstimos de um período posterior ao do desenvolvimento. É a prova mais próxima da realidade: o modelo está prevendo o futuro, com dados que só existiram depois que ele foi construído.

Uma queda grande de desempenho entre o teste comum e o fora do tempo indica que o modelo depende de padrões que mudaram com o tempo.

### 10.7 O ciclo de vida de um modelo

Em uma instituição financeira, um modelo de crédito passa por estas etapas:

1. **Definição do problema:** qual produto, qual público, qual a definição de default (ex.: atraso acima de 90 dias), qual o horizonte (ex.: 12 meses).
2. **Amostragem:** escolha das safras de desenvolvimento e de validação fora do tempo.
3. **Preparação dos dados:** limpeza, criação de variáveis, faixas.
4. **Desenvolvimento:** seleção de variáveis, treino, calibração.
5. **Documentação:** tudo o que foi feito, por quê, e as limitações conhecidas.
6. **Validação independente:** outra equipe, que não participou do desenvolvimento, refaz os testes, questiona escolhas e tenta "quebrar" o modelo.
7. **Aprovação em comitê:** risco, negócio e, às vezes, a diretoria.
8. **Implantação:** o modelo entra no motor de decisão de crédito.
9. **Monitoramento:** todo mês, acompanham-se PSI, CSI, KS, Gini, calibração, taxa de aprovação e as decisões do analista que contrariam o modelo (*overrides*).
10. **Recalibração ou redesenvolvimento:** quando os indicadores pioram além dos limites definidos.

**Por que tanta etapa?** Porque modelos errados causam perdas financeiras enormes e podem prejudicar clientes. Essa disciplina é chamada de **gestão de risco de modelo**.

### Resumo do capítulo

- KS é a maior distância entre as distribuições acumuladas de bons e maus; acima de 0,40 é muito bom.
- A taxa de default precisa cair de forma consistente ao longo dos decis de score.
- PSI mede se a população mudou; acima de 0,25 exige investigação e possivelmente recalibração.
- CSI mostra qual variável mudou; backtesting compara PD prevista com default observado.
- Modelos seguem um ciclo de vida com validação independente e monitoramento mensal.

### Teste seu conhecimento

1. Calcule o PSI para quatro faixas com distribuição esperada de 25% em cada uma e distribuição atual de 10%, 20%, 30% e 40%. Qual a leitura?
2. Numa tabela de ordenação, o decil 6 tem taxa de default de 9% e o decil 5, de 7%. O que isso indica?
3. O PSI do score está em 0,30, mas o KS do mês continua igual ao do desenvolvimento. Como você interpretaria?
4. Por que a validação deve ser feita por uma equipe independente?

## 11. Regulação e contexto brasileiro

**Neste capítulo você vai aprender:** como o Acordo de Basileia usa PD, LGD e EAD para definir o capital dos bancos, como funcionam a IFRS 9 e a Resolução CMN 4.966 na provisão para perdas, as diferenças entre PD "do ciclo" e PD "do momento", e os cuidados legais com dados e discriminação.

### 11.1 O Acordo de Basileia

O **Comitê de Basileia** reúne os bancos centrais das principais economias e define padrões para que os bancos tenham **capital suficiente** para absorver perdas inesperadas. No Brasil, as regras são implementadas pelo **Conselho Monetário Nacional (CMN)** e pelo **Banco Central**.

Para o risco de crédito, há duas abordagens:

- **Padronizada:** o regulador define pesos de risco fixos por tipo de exposição. Mais simples, usada pela maioria das instituições.
- **IRB** (*Internal Ratings-Based*, baseada em classificações internas): o banco, **com autorização do regulador**, usa os próprios modelos para estimar os parâmetros de risco.
  - No **IRB básico** (*foundation*), o banco estima a **PD** e usa valores regulatórios para LGD e EAD (por exemplo, a LGD de 45% para exposições sem garantia, a mesma usada no curso).
  - No **IRB avançado** (*advanced*), o banco estima também **LGD**, **EAD** e o prazo (**M**).

Na abordagem IRB, as exigências são altas: histórico longo de dados, PD de **longo prazo** (que considera um ciclo econômico completo), LGD de **períodos de crise** (*downturn LGD*), pisos mínimos, testes de estresse e validação independente.

### 11.2 Provisão: IFRS 9 e Resolução CMN 4.966

A **provisão** é a reserva contábil para perdas de crédito. Durante muito tempo, as regras exigiam provisão só depois que o problema aparecia (modelo de "perda incorrida"). A crise de 2008 mostrou que isso era tarde demais.

A norma internacional **IFRS 9** (no Brasil, o pronunciamento **CPC 48**) passou a exigir provisão pela **perda esperada**, antecipando as perdas. Para as instituições reguladas pelo Banco Central, a **Resolução CMN 4.966/2021**, em vigor desde **1º de janeiro de 2025**, trouxe essa lógica e substituiu a antiga Resolução 2.682.

A ideia central são os **três estágios**:

| Estágio | Situação do cliente | Perda esperada considerada |
|---|---|---|
| **1** | Sem aumento significativo de risco desde a concessão | Perda esperada dos **próximos 12 meses** |
| **2** | Aumento significativo de risco (ex.: atraso acima de 30 dias, piora relevante do score) | Perda esperada de **toda a vida** da operação |
| **3** | Problema de recuperação de crédito (ex.: atraso acima de 90 dias) | Perda de toda a vida, com o default já ocorrido |

**Exemplo:** um financiamento de 48 meses, no estágio 1, tem provisão calculada com a PD de 12 meses. Se o cliente atrasa 40 dias e vai para o estágio 2, a provisão passa a considerar a probabilidade de default ao longo de **todos os meses restantes**, e salta de valor. Por isso, modelos de **PD lifetime** (de vida inteira) se tornaram uma demanda forte nos bancos brasileiros.

Outra exigência importante: a perda esperada deve ser **forward-looking**, isto é, incorporar **cenários macroeconômicos futuros** (desemprego, juros, PIB), normalmente com cenários otimista, base e pessimista ponderados.

### 11.3 PD do ciclo (TTC) e PD do momento (PIT)

| | PD TTC (*through-the-cycle*) | PD PIT (*point-in-time*) |
|---|---|---|
| O que reflete | A média de longo prazo, ao longo de um ciclo econômico completo | As condições atuais da economia e do cliente |
| Como reage a uma crise | Muda pouco | Sobe rapidamente |
| Uso principal | Capital regulatório (Basileia) | Provisão (IFRS 9 / 4.966), precificação |

**Analogia:** a PD TTC é como a temperatura média anual de uma cidade; a PD PIT é a previsão do tempo para amanhã. Para planejar a construção de uma casa, use a média; para decidir se leva guarda-chuva, use a previsão.

### 11.4 Dados, privacidade e discriminação

- **LGPD:** a proteção do crédito é uma base legal para tratar dados pessoais, mas o titular tem direito de pedir **revisão de decisões tomadas exclusivamente de forma automatizada** e de receber informações sobre os critérios usados.
- **Cadastro Positivo:** desde a Lei Complementar 166/2019, os consumidores são incluídos automaticamente (podendo pedir a saída), o que ampliou o histórico de pagamentos disponível para os modelos.
- **SCR do Banco Central:** consolida as operações de crédito do cliente em todo o sistema; a consulta exige autorização do cliente.
- **Código de Defesa do Consumidor:** garante acesso às informações de cadastro e de score.
- **Discriminação:** variáveis sensíveis (raça, religião, gênero, orientação sexual, origem) não podem ser usadas. Mas atenção ao **viés indireto**: uma variável aparentemente neutra, como o CEP, pode funcionar como substituta de uma característica protegida. Boas práticas incluem testar o desempenho e as taxas de aprovação do modelo entre grupos.

### 11.5 Temas avançados que vale conhecer

- **Reject inference:** o modelo só aprende com quem foi **aprovado** no passado (dos negados, nunca se soube se pagariam). Técnicas como *parceling* e *augmentation* tentam estimar o comportamento dos negados para reduzir esse viés.
- **Análise de safras (vintage):** acompanhar, para cada mês de concessão, a evolução da inadimplência ao longo do tempo. Mostra se as safras recentes estão melhores ou piores.
- **Matrizes de migração:** probabilidades de um cliente passar de uma faixa de risco ou de atraso para outra em um período. São base para PDs de vários anos.
- **Modelos de LGD:** geralmente em duas etapas: a probabilidade de recuperar algo e, se recuperar, quanto.
- **Modelos de EAD e CCF** (*credit conversion factor*): para produtos rotativos como cartão e cheque especial, estimam quanto do limite não usado será utilizado até o default.
- **Testes de estresse:** como as perdas se comportariam num cenário severo de recessão.

### Resumo do capítulo

- Basileia define o capital; na abordagem IRB, o banco estima PD (e, no avançado, LGD e EAD) com modelos próprios.
- IFRS 9 e a Resolução CMN 4.966 exigem provisão por perda esperada, com três estágios e visão prospectiva.
- PD TTC (média do ciclo) serve ao capital; PD PIT (momento atual) serve à provisão e ao preço.
- LGPD, Cadastro Positivo, SCR e regras contra discriminação moldam quais dados podem ser usados e como.

### Teste seu conhecimento

1. Qual a diferença entre o IRB básico e o avançado?
2. Um cliente no estágio 1 atrasa 45 dias. O que muda no cálculo da provisão?
3. Durante uma recessão, qual das duas PDs (TTC ou PIT) sobe mais rápido? Por quê?
4. O que é reject inference e por que ele é necessário?

## 12. Preparação para a entrevista

**Neste capítulo você vai encontrar:** um roteiro de estudo, as perguntas mais frequentes com respostas comentadas, um caso completo ("como você construiria um modelo de PD do zero?") e dicas práticas para o processo seletivo.

### 12.1 Roteiro de estudo sugerido

| Dia | Ler | Praticar |
|---|---|---|
| 1 | Capítulos 1, 2 e 3 | Notebook 01 e exercícios dos capítulos 1 e 3 |
| 2 | Capítulos 4 e 5 | Notebook 02 e exercícios dos capítulos 4 e 5 |
| 3 | Capítulo 6 | Notebook 03 e exercícios do capítulo 6 |
| 4 | Capítulos 7 e 8 | Notebook 04 e exercícios dos capítulos 7 e 8 |
| 5 | Capítulos 9, 10 e 11 | Notebook 05 e exercícios dos capítulos 9 a 11 |
| 6 | Capítulo 12 | Responder as perguntas em voz alta e apresentar o caso da seção 12.3 |

**Dica:** no dia 6, tente explicar cada conceito como se estivesse ensinando alguém que não é da área. Se você consegue explicar AUC, WoE e PSI de forma simples, está preparado.

### 12.2 Perguntas frequentes e como respondê-las

**1. O que é perda esperada e como ela é usada?**
É `PD × LGD × EAD`, a perda média esperada de uma operação ou carteira. É usada na **precificação** (os juros precisam cobri-la), na **provisão** contábil (IFRS 9 / 4.966) e na **decisão de concessão**. A perda que excede essa média, em cenários ruins, é a perda inesperada, coberta pelo **capital**.

**2. Como você define a variável-alvo de um modelo de concessão?**
Default como atraso superior a 90 dias (ou outro evento de não pagamento) dentro de uma **janela de desempenho**, por exemplo 12 meses após a concessão. As variáveis explicativas vêm da **janela de observação**, antes ou no momento da concessão. Também é preciso decidir como tratar casos especiais: renegociações, fraudes, contas canceladas e operações ainda sem tempo suficiente de observação.

**3. Por que a acurácia não é uma boa métrica em crédito?**
Porque as classes são desbalanceadas. Com 5% de inadimplência, um modelo que aprova todos tem 95% de acurácia e não serve para nada. Prefira AUC/Gini e KS (ordenação), recall do default, calibração e o **impacto financeiro** da política.

**4. Qual a diferença entre discriminação e calibração?**
Discriminação é ordenar bem os clientes por risco (AUC, KS). Calibração é a PD prevista coincidir com a taxa observada (curva de calibração, Brier, backtesting). Um modelo pode ordenar muito bem e estar descalibrado, o que é perigoso para preço e provisão. A calibração pode ser corrigida sem alterar a ordenação.

**5. Como você escolhe o ponto de corte?**
Montando uma **tabela de estratégias**: para cada taxa de aceitação, calculo bad rate, volume e resultado econômico (juros dos bons menos perdas dos maus, custos de captação e operação). Escolho o ponto que maximiza o resultado respeitando o apetite de risco (por exemplo, uma bad rate máxima). Lembro que o custo de aprovar um mau é muito maior que o de negar um bom.

**6. Logística ou XGBoost?**
Depende do uso. A logística é interpretável, estável, bem calibrada e amplamente aceita por reguladores; com WoE, costuma ser muito competitiva. O XGBoost geralmente discrimina melhor por capturar não linearidades e interações, mas exige mais cuidado com explicabilidade (SHAP, restrições de monotonicidade), calibração e governança. Uma estratégia comum é campeão (logística) e desafiante (XGBoost).

**7. Como você lida com classes desbalanceadas?**
Primeiro, avaliando com as métricas certas. Depois, ajustando o limiar e, se necessário, usando pesos (`scale_pos_weight`, `class_weight`) ou reamostragem **só no treino**. Se a reamostragem distorcer as PDs, recalibro antes de usá-las.

**8. O que são WoE e IV?**
WoE é o logaritmo da razão entre a proporção de bons e de maus em cada faixa de uma variável; transforma a variável numa escala linear no log-odds. IV soma a diferença entre bons e maus ponderada pelo WoE e mede o poder preditivo: abaixo de 0,02 é inútil, entre 0,1 e 0,3 é médio, acima de 0,5 é suspeito de vazamento.

**9. O que é o KS e qual valor é bom?**
É a maior distância entre as distribuições acumuladas de score de bons e maus. Em varejo, acima de 0,30 é bom e acima de 0,40 é muito bom. Valores muito altos merecem investigação.

**10. O que é PSI e o que você faz se ele subir?**
Mede a mudança na distribuição do score entre o desenvolvimento e a população atual. Abaixo de 0,10 é estável; acima de 0,25 é mudança relevante. Se subir, investigo com o CSI qual variável mudou, verifico se a ordenação (KS, Gini) e a calibração foram afetadas e, se necessário, proponho recalibração ou redesenvolvimento.

**11. O que é vazamento de dados? Dê um exemplo.**
É usar no treino informação que não estaria disponível no momento da decisão. Exemplos: usar o atraso atual para prever um default que só aconteceu depois da concessão; calcular estatísticas de limpeza com a base de teste. O sintoma típico é desempenho excelente no desenvolvimento e ruim em produção.

**12. O que é reject inference?**
A correção do viés de só conhecer o desempenho dos clientes aprovados no passado. Sem ela, o modelo pode subestimar o risco de perfis que historicamente eram negados.

**13. Qual a diferença entre PD TTC e PIT?**
TTC é a média de um ciclo econômico, estável, usada no capital. PIT reflete as condições atuais, reage rapidamente, e é usada em provisão (IFRS 9 / 4.966) e precificação.

**14. Como você monitora um modelo em produção?**
Mensalmente: PSI e CSI (estabilidade), KS e Gini por safra (discriminação), PD prevista contra default observado (calibração e backtesting), taxa de aprovação e overrides. Com limites de alerta definidos e um plano de ação para cada caso.

**15. Como explicar a um cliente por que o crédito foi negado?**
Com um scorecard, indicando as características que mais tiraram pontos (por exemplo, comprometimento de renda alto). Com um modelo de machine learning, usando SHAP para identificar as variáveis que mais aumentaram a PD daquele cliente. A explicação precisa ser compreensível e não pode envolver variáveis proibidas.

**16. Seu modelo tem AUC de 0,97 no teste. O que você faz?**
Desconfio antes de comemorar. Verifico vazamento (variáveis posteriores à concessão, identificadores, duplicidades entre treino e teste), confiro o IV de cada variável, testo numa amostra fora do tempo e reviso a definição do alvo.

### 12.3 Caso completo: "Como você construiria um modelo de PD do zero?"

Essa pergunta é muito comum e permite mostrar visão de ponta a ponta. Uma resposta bem estruturada:

1. **Entender o negócio:** qual produto (empréstimo pessoal, cartão, consignado)? Qual o público? Qual decisão o modelo vai apoiar (aprovação, limite, preço)? Há restrições regulatórias?
2. **Definir o alvo:** default como atraso acima de 90 dias em até 12 meses após a concessão. Definir a janela de observação e as safras de desenvolvimento e de validação fora do tempo.
3. **Reunir os dados:** cadastro, birô, dados internos, Open Finance, garantindo que todas as variáveis existam **no momento da decisão** e que o uso esteja de acordo com a LGPD.
4. **Explorar e preparar:** análise exploratória, tratamento de outliers e faltantes, criação de variáveis (comprometimento de renda, consultas recentes, utilização de limites).
5. **Selecionar variáveis:** faixas e WoE, IV, correlação entre variáveis, estabilidade no tempo (CSI) e sentido de negócio.
6. **Modelar:** uma regressão logística com WoE como base e um XGBoost como desafiante, com validação cruzada e ajuste de hiperparâmetros.
7. **Avaliar:** AUC, Gini, KS, tabela de ordenação, curva de calibração, desempenho fora do tempo e por segmentos.
8. **Calibrar:** ajustar a PD ao nível desejado (PIT para preço e provisão, TTC para capital).
9. **Definir a política:** tabela de estratégias, ponto de corte, faixas de preço, regras complementares (por exemplo, negar quem tem restrição grave no birô).
10. **Documentar e validar:** documentação completa e validação independente; aprovação em comitê.
11. **Implantar e monitorar:** motor de decisão, testes em paralelo, monitoramento mensal com PSI, KS e backtesting.

**Para impressionar:** cite riscos e cuidados em cada etapa: vazamento, reject inference, viés contra grupos protegidos, estabilidade no tempo e a necessidade de explicar decisões.

### 12.4 Dicas práticas para o processo seletivo

- **Teste técnico em Python:** pratique pandas (filtros, `groupby`, `crosstab`, `merge`), treino de modelos no scikit-learn e cálculo manual de AUC, KS e PSI. Os notebooks deste curso são um bom treino.
- **SQL:** muitas vagas cobram SQL para montar bases de modelagem (junções, agregações por cliente, janelas de tempo). Vale revisar `JOIN`, `GROUP BY` e funções de janela.
- **Estatística:** revise probabilidade, testes de hipótese, intervalo de confiança e a lógica da máxima verossimilhança.
- **Negócio:** mostre que você entende que o objetivo final é **resultado com risco controlado**, e não a maior AUC possível.
- **Comunicação:** pratique explicar um resultado técnico para alguém de negócio em dois minutos.
- **Perguntas para fazer ao entrevistador:** que produtos e segmentos a área modela? Os modelos são de concessão, comportamento ou provisão? Como é a estrutura de validação? Usam machine learning em produção?

## Glossário

| Termo | Significado |
|---|---|
| **Adimplente** | Cliente que paga em dia |
| **AUC** | Área sob a curva ROC; probabilidade de o modelo ordenar corretamente um par mau/bom |
| **Backtesting** | Comparação entre a PD prevista e o default observado depois |
| **Bad rate** | Taxa de default entre os clientes aprovados |
| **Bagging** | Combinação de modelos independentes treinados em amostras sorteadas (ex.: Random Forest) |
| **Birô de crédito** | Empresa que reúne informações de crédito (Serasa, SPC, Boa Vista, Quod) |
| **Boosting** | Combinação de modelos em sequência, cada um corrigindo os erros dos anteriores |
| **Brier score** | Média do erro quadrático entre a PD prevista e o resultado real |
| **Calibração** | Aderência entre a PD prevista e a taxa de default observada |
| **CSI** | Índice de estabilidade calculado para cada variável |
| **Default** | Inadimplência; em geral, atraso acima de 90 dias |
| **EAD** | Exposição no momento do default |
| **Early stopping** | Interromper o treino quando a métrica de validação para de melhorar |
| **EL (perda esperada)** | PD × LGD × EAD |
| **Falso negativo** | Mau cliente aprovado pelo modelo |
| **Falso positivo** | Bom cliente negado pelo modelo |
| **Gini** | 2 × AUC − 1 |
| **Hiperparâmetro** | Configuração do modelo definida antes do treino |
| **IFRS 9 / CPC 48** | Norma contábil de instrumentos financeiros, com provisão por perda esperada |
| **IRB** | Abordagem de Basileia em que o banco usa modelos internos para o capital |
| **IV** | Information Value; poder preditivo de uma variável |
| **KS** | Maior distância entre as distribuições acumuladas de bons e maus |
| **LGD** | Fração da exposição perdida em caso de default |
| **Limiar (ponto de corte)** | PD ou score que separa aprovação de negativa |
| **Log-odds (logit)** | Logaritmo natural das odds |
| **Odds** | PD / (1 − PD); ou bons / maus |
| **One-hot encoding** | Transformar categorias em colunas 0/1 |
| **Outlier** | Valor muito diferente da maioria |
| **Overfitting** | Modelo que decora o treino e generaliza mal |
| **PD** | Probabilidade de default em um horizonte (em geral, 12 meses) |
| **PDO** | Pontos necessários para dobrar as odds no scorecard |
| **Precisão** | Dos apontados como default, a fração que de fato deu default |
| **Provisão** | Reserva contábil para perdas de crédito |
| **PSI** | Índice de estabilidade da população |
| **Recall** | Dos defaults reais, a fração detectada pelo modelo |
| **Reject inference** | Técnicas para corrigir o viés de só observar os aprovados |
| **Resolução CMN 4.966** | Norma brasileira de instrumentos financeiros e provisão, em vigor desde 2025 |
| **Safra (vintage)** | Conjunto de operações concedidas no mesmo período |
| **Scorecard** | Tabela de pontos por faixa de cada variável |
| **SHAP** | Método para explicar a contribuição de cada variável numa previsão |
| **Taxa de aceitação** | Porcentagem dos pedidos aprovados |
| **TTC / PIT** | PD média do ciclo econômico / PD das condições atuais |
| **Vazamento (leakage)** | Uso de informação indisponível no momento da decisão |
| **WoE** | Weight of Evidence = ln(% bons / % maus) |

## Respostas dos exercícios

### Capítulo 1

1. `EL = 0,03 × 0,50 × 20.000 = R$ 300`.
2. Porque o imóvel serve de garantia: em caso de default, a instituição pode retomá-lo e vendê-lo, recuperando boa parte do valor. No empréstimo pessoal não há garantia, e a recuperação depende só da cobrança.
3. A perda esperada é uma **média**. Com esse cliente, o banco ou não perde nada (se ele pagar) ou perde uma fração grande do empréstimo (se der default). Os R$ 180 só se confirmam, em média, numa carteira com muitos clientes parecidos.
4. O de concessão avalia **novos pedidos**, com dados do cadastro e do birô. O de comportamento avalia **quem já é cliente**, usando principalmente o histórico de pagamentos na própria instituição.

### Capítulo 3

1. Que morar de aluguel está associado a risco maior, e que a moradia é uma variável informativa para o modelo. (Não prova causa: pode refletir renda, idade e estabilidade.)
2. Porque rendas altas são valores **reais e válidos**. A regra do IQR só indica valores atípicos; apagá-los eliminaria informação verdadeira e enviesaria o modelo.
3. Soma = 60; **média = 6,0 anos**. Ordenados, os valores centrais são 2 e 3; **mediana = 2,5 anos**. A mediana é melhor, porque não é distorcida pelo valor extremo de 37 anos.
4. Usar "dias de atraso no mês 6" ou "foi enviado para cobrança" como variável, informações que só existem depois da concessão.

### Capítulo 4

1. Com 2 consultas: log-odds = −2 + 0,5 × 2 = −1; PD = 1 / (1 + e^1) = 1 / 3,718 = **26,9%**. Com 6 consultas: log-odds = −2 + 3 = 1; PD = 1 / (1 + e^−1) = 1 / 1,368 = **73,1%**.
2. e^0,5 = **1,65**. Cada consulta adicional multiplica as odds de default por 1,65, ou seja, aumenta as chances em 65%.
3. Porque o modelo interpretaria os números como uma escala ordenada e proporcional (como se "outra" moradia valesse quatro vezes "aluguel"), o que não faz sentido. O one-hot trata cada categoria de forma independente.
4. Um sinal contraintuitivo: ter default anterior deveria **aumentar** o risco. Pode ser multicolinearidade (a nota do empréstimo já incorpora o default anterior), erro nos dados ou problema de amostra. É preciso investigar antes de aprovar o modelo.

### Capítulo 5

1. VP = 210; FP = 400 − 210 = 190; FN = 300 − 210 = 90; VN = 1.700 − 190 = 1.510. Precisão = 210 / 400 = **52,5%**. Recall = 210 / 300 = **70%**. Acurácia = (210 + 1.510) / 2.000 = **86%**.
2. Acertaria os 1.700 adimplentes: 1.700 / 2.000 = **85%**, quase igual ao modelo, mostrando como a acurácia engana.
3. Gini = 2 × 0,75 − 1 = **0,50**. Em 75% dos pares formados por um inadimplente e um adimplente sorteados, o modelo dá PD maior ao inadimplente.
4. Porque mais clientes ficam com PD acima do limiar e passam a ser classificados como default. Assim, uma parcela maior dos inadimplentes reais é capturada (embora mais bons clientes também sejam negados).

### Capítulo 6

1. No bagging, muitos modelos são treinados de forma independente, em amostras diferentes, e as previsões são combinadas por média. No boosting, os modelos são treinados em sequência e cada um aprende a corrigir os erros acumulados dos anteriores.
2. Porque cada árvore faz uma correção menor; para chegar ao mesmo nível de ajuste, são necessárias mais correções, ou seja, mais árvores.
3. **Overfitting**: o modelo está decorando o treino. Soluções: usar early stopping, reduzir `max_depth`, aumentar a regularização (`min_child_weight`, `reg_lambda`), usar `subsample` e `colsample_bytree` menores ou diminuir a taxa de aprendizado.
4. Para **ordenar** os clientes, não necessariamente. Mas, se a PD for usada para preço, provisão ou perda esperada, sim: ela está superestimada e precisa ser recalibrada para refletir a taxa real.

### Capítulo 7

1. Ele **ordena** bem, mas está **descalibrado**: subestima o risco nessa faixa. Seria perigoso para precificação, provisão e capital, que dependem do nível correto da PD.
2. Cliente 1: (0,30 − 1)² = 0,49. Cliente 2: (0,05 − 0)² = 0,0025. Brier = (0,49 + 0,0025) / 2 = **0,246**.
3. Porque a recalibração é uma transformação **crescente** da PD: quem tinha PD maior continua com PD maior. Como a AUC depende só da ordem, ela não muda.

### Capítulo 8

1. 320 / 4.000 = **8%**.
2. Porque os pedidos de maior risco (com PD muito alta) geram perdas, via LGD sobre o valor emprestado, muito maiores que os juros que os bons clientes pagam. Incluí-los destrói valor.
3. Porque ela considera que cada bom cliente gera um ganho igual ao valor emprestado, e não apenas os juros. Superestimando o ganho dos bons, compensa aprovar mais gente.
4. EL = 5.000 × 0,50 × (500 × 0,06 + 300 × 0,15 + 200 × 0,30) = 2.500 × (30 + 45 + 60) = 2.500 × 135 = **R$ 337.500**.

### Capítulo 9

1. % bons = 1.000 / 5.000 = 20%; % maus = 100 / 1.000 = 10%. WoE = ln(20 / 10) = ln(2) = **+0,693**. A faixa é menos arriscada que a média.
2. Investigaria **vazamento**: verificaria se a variável existe de fato no momento da concessão, como é calculada e se não deriva do próprio desfecho. Também testaria a estabilidade no tempo.
3. Odds de bom = 0,80 / 0,20 = 4. Score = 487,12 + 28,85 × ln(4) = 487,12 + 28,85 × 1,386 = 487,12 + 40,0 = **527 pontos**.
4. Porque, com WoE maior indicando faixas melhores, o coeficiente esperado é negativo (mais WoE, menos risco). Um sinal positivo geralmente indica multicolinearidade entre variáveis e torna o scorecard incoerente.

### Capítulo 10

1. Faixa 1: (0,10 − 0,25) × ln(0,4) = 0,137. Faixa 2: (0,20 − 0,25) × ln(0,8) = 0,011. Faixa 3: (0,30 − 0,25) × ln(1,2) = 0,009. Faixa 4: (0,40 − 0,25) × ln(1,6) = 0,071. **PSI = 0,228**: mudança moderada, que pede investigação.
2. Uma **quebra de ordenação**: o modelo não está distinguindo bem os clientes nessa região do score. Pode ser ruído (amostra pequena) ou um problema real, a ser investigado.
3. A população mudou (PSI alto), mas o modelo continua ordenando bem (KS estável). Investigaria com o CSI a causa da mudança e verificaria a **calibração**: com um público diferente, o nível das PDs pode ter mudado, mesmo com a ordem preservada.
4. Para evitar conflito de interesse e "cegueira" de quem construiu o modelo. Uma equipe independente questiona premissas e encontra erros que os desenvolvedores não veriam.

### Capítulo 11

1. No IRB básico, o banco estima só a PD e usa valores regulatórios para LGD e EAD. No avançado, estima também LGD, EAD e o prazo.
2. O cliente tende a migrar para o **estágio 2** (aumento significativo de risco). A provisão deixa de considerar só a perda esperada de 12 meses e passa a considerar a de **toda a vida** da operação, aumentando de valor.
3. A **PD PIT**, porque reflete as condições atuais da economia. A TTC representa a média de um ciclo inteiro e, por construção, muda pouco.
4. É o conjunto de técnicas que estimam como os clientes **negados** teriam se comportado. É necessário porque o modelo só aprende com os aprovados, cujo perfil é diferente; sem correção, ele pode avaliar mal justamente os perfis que costumavam ser negados.
