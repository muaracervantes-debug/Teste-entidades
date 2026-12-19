# GPU-3A: arquitetura de implementação correta

## Objetivo

Produzir exatamente os pares de círculos com sobreposição estrita retornados por
`SpatialHashDetector`, sem descartar referências ou pares por limites fixos por
célula ou por agente. O algoritmo continua sendo um broadphase por células,
executado na GPU.

## Representação das células

A CPU calcula, para cada agente, o AABB `[x-r, x+r] x [y-r, y+r]` usando a
mesma conversão em `f64` e `floor` usada pelo detector de referência. Ela
também calcula a origem mínima global das células. As coordenadas enviadas à GPU
são deslocadas por essa origem e representadas por `u32`; assim, coordenadas
negativas do mundo são preservadas sem exigir inteiros de 64 bits no WGSL.
Se a extensão total do domínio não couber em `u32`, o caso deve falhar
explicitamente antes do dispatch.

## Construção da tabela

1. A CPU calcula o número exato de referências agente-célula e os ranges de
   cada agente, com verificações de overflow.
2. A GPU recebe ranges e um buffer de referências dimensionado para esse total.
3. Um dispatch por agente percorre todas as células do seu AABB.
4. Cada referência obtém um índice global com `atomicAdd` e é ligada à cabeça
   do bucket hash por `atomicExchange`.
5. Cada nó armazena o agente, as coordenadas completas da célula e o próximo
   índice. Colisões de hash são resolvidas percorrendo a lista e comparando as
   coordenadas completas; não existe capacidade fixa por bucket.
6. O dispatch seguinte só começa após o término do dispatch de inserção, de
   modo que todos os nós e encadeamentos estejam publicados.

O tamanho da tabela hash é escolhido como potência de dois a partir do número
de referências, respeitando os limites de buffer e de binding do adaptador.
Uma tabela cheia não descarta nós: colisões permanecem na lista encadeada.
Falha de alocação ou limite do dispositivo é reportado como erro, nunca como
resultado válido.

## Geração sem duplicações

Para cada agente, a GPU percorre todas as células do seu AABB e as listas
correspondentes. Um par `(a,b)`, com `a < b`, só é considerado na célula
canônica:

`(max(a.min_cell_x, b.min_cell_x), max(a.min_cell_y, b.min_cell_y))`.

Essa é a mesma regra usada por `SpatialHashDetector` e garante que dois AABBs
que compartilham várias células produzam o par uma única vez. A filtragem final
usa distância ao quadrado e soma dos raios.

## Saída de tamanho exato

A saída não usa um máximo arbitrário por agente. O fluxo é:

1. Um dispatch conta os pares válidos atribuídos a cada agente.
2. A contagem é lida de volta e a CPU calcula prefix offsets com operações
   verificadas.
3. A CPU aloca o buffer de pares com o tamanho exato.
4. Um segundo dispatch repete a enumeração e grava cada par no intervalo
   exclusivo do agente, definido pelos offsets.
5. A GPU retorna contagens e estado de erro; qualquer inconsistência invalida
   a execução.

O prefix sum na CPU é intencional nesta primeira versão: mantém a alocação
exata e elimina uma implementação paralela adicional de scan antes da
correção funcional. A medição end-to-end deve incluir essa transferência e
essa etapa de alocação.

## Validação

- Comparar a lista ordenada de pares GPU com `SpatialHashDetector`.
- Em populações pequenas, comparar também com `BruteForceDetector`.
- Verificar contagem, índices, ordenação, pares duplicados e pares ausentes.
- Cobrir raios variados, AABBs multicélula, coordenadas negativas, limites de
  célula, tangência, alta densidade e colisões deliberadas de hash.
- Fazer overflow de contagem, range, índice ou tamanho de buffer falhar
  explicitamente.
- Não otimizar até a equivalência passar nos testes adversariais.

## Limites explícitos

A primeira implementação usa coordenadas de célula relativas em `u32`, com
validação prévia de que o domínio cabe nessa representação. Ela não deve
silenciosamente truncar coordenadas nem contagens. Os limites de tamanho de
buffer e de binding são consultados no adaptador antes de alocar recursos.
