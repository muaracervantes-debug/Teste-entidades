# Experimento de simulacao na GPU

## Objetivo

Investigar se transferir a atualizacao em massa das entidades para a GPU reduz o custo de simulacao em comparacao com a implementacao CPU existente, sem alterar ou substituir o caminho CPU.

## Estado inicial auditado

- O projeto usa Rust 2024 e exige Rust 1.87 ou superior.
- A dependencia opcional `wgpu 31.0.1` ja existe.
- A dependencia opcional `winit 0.30.13` ja existe.
- A feature `desktop` habilita ambas.
- O executavel e o benchmark atuais continuam headless por padrao.
- A CI existente valida o build headless e compila a feature `desktop`.

## GPU-0 — Validacao do ambiente

O utilitario `src/bin/gpu_probe.rs` lista adaptadores, seleciona um, cria um device, executa um compute shader que transforma `41` em `42` e faz readback:

```bash
cargo run --release --features desktop --bin gpu-probe
```

GPU-0 foi executado localmente com sucesso em uma Intel UHD Graphics usando Vulkan. O resultado confirmou a execucao do shader e o readback.

## GPU-1 — Movimento de entidades

Implementado em `src/bin/gpu_movement.rs`, sem colisao e sem alterar o caminho CPU.

O teste executa:
- Populacoes de 1.000, 10.000, 50.000 e 100.000 entidades.
- Estado inicial deterministico compartilhado entre CPU e GPU.
- Integracao explicita `position += velocity * dt`, com timestep de 1/60 s.
- Um warmup e cinco repeticoes medidas por populacao.
- Validacao numerica de todas as posicoes GPU contra a referencia CPU, com tolerancia absoluta de 1e-5.
- Medicao CPU, upload e sincronizacao, codificacao CPU dos comandos, dispatch + readback + sincronizacao e tempo total GPU ponta a ponta.
- Mediana das repeticoes e fator CPU/GPU total.

Executar pelo terminal:

```bash
cargo run --release --features desktop --bin gpu-movement
```

Ou executar `run-gpu-movement.bat` na raiz do repositorio. O arquivo JSON e salvo como `gpu-movement-results.json` por padrao. Um caminho alternativo pode ser passado como argumento ao binario.

### Interpretacao das medicoes

A implementacao nao habilita GPU timestamp queries. Portanto, nao afirma medir isoladamente o tempo de execucao do shader. `gpu_upload_and_sync_ns` mede a escrita do buffer e a espera pela conclusao; `gpu_compute_plus_readback_sync_ns` inclui dispatch, copia do buffer e espera pelo mapeamento; `gpu_end_to_end_ns` inclui upload, sincronizacao, dispatch e readback. O tempo de decodificacao/validacao no host fica fora da janela GPU ponta a ponta.

A comparacao CPU/GPU e um microbenchmark de integracao simples, nao uma conclusao sobre desempenho do jogo completo. O custo de criar buffers e bind groups esta dentro do tempo total GPU, pois faz parte do caminho atual do prototipo.

## GPU-2 — Visualizacao

Prototipo implementado em `src/bin/gpu_visualization.rs`.

- Abre uma janela com `winit` e apresenta frames com `wgpu`.
- Faz o upload do estado inicial uma unica vez para um storage buffer residente na GPU.
- Atualiza posicoes em compute shader com Fixed Timestep de 1/60 s, independente do FPS de renderizacao, e wrap nas bordas.
- Usa acumulador de tempo real: frames rapidos podem apenas renderizar, sem avancar a simulacao; quando necessario, executa varios passos fixos antes de renderizar.
- Limita o delta de um frame a 250 ms para evitar uma sequencia excessiva de passos apos travamentos ou pausas do sistema.
- Pausar interrompe o acumulo do tempo de simulacao; retomar nao tenta compensar o tempo em que ficou pausada.
- Renderiza as entidades por instancing: seis vertices por instancia, sem criar geometria individual na CPU.
- O mesmo buffer de entidades e compartilhado entre compute e vertex shader. Nao ha readback de posicoes por frame.
- Populacao padrao: 100.000; argumento opcional permite testar outra populacao entre 1 e 1.000.000.
- Barra de titulo informa FPS aproximado. Espaco pausa/retoma e Esc fecha. FPS mede renderizacao; a simulacao avanca a 60 passos por segundo quando o sistema consegue acompanhar.
- Ao encerrar a janela, grava `gpu-visualization-results.json` com populacao, adaptador/backend, duracao, tempo pausado, frames apresentados, FPS medio, passos de simulacao, UPS medio e timestep. Um segundo argumento do binario permite escolher outro caminho.
- O caminho headless e os benchmarks de colisao nao sao alterados.

Executar pelo terminal:

```bash
cargo run --release --features desktop --bin gpu-visualization
```

Ou executar `run-gpu-visualization.bat`. Para escolher a populacao, passe um numero como argumento, por exemplo `run-gpu-visualization.bat 50000`.

Este prototipo valida o fluxo de simulacao e renderizacao residentes na GPU; nao e ainda um benchmark comparativo CPU/GPU. O FPS depende do adaptador, driver, resolucao, densidade visual e sincronizacao de apresentacao. Nao ha readback continuo nem medicao isolada de tempo de compute shader.

## GPU-3A — Broadphase Spatial Hash

Implementado em `src/bin/gpu_broadphase.rs`, sem alterar a simulacao ou a visualizacao GPU-2.

- O primeiro dispatch calcula a celula de cada entidade e insere seu indice em uma tabela hash GPU.
- O segundo dispatch consulta as nove celulas vizinhas e produz pares candidatos unicos, sempre com `i < j`.
- Colisao de chaves hash e tratada comparando as coordenadas reais das celulas armazenadas.
- Tabela com 131.072 buckets e capacidade de 32 entidades por bucket; cada entidade pode emitir ate 72 candidatos. A capacidade de bucket foi aumentada apos a validacao revelar overflow causado por colisoes de hash; o limite de candidatos e independente e qualquer overflow continua invalidando o caso.
- Qualquer overflow de bucket ou de candidatos invalida o caso, sem aceitar resultados truncados.
- Testa 1.000, 10.000, 50.000 e 100.000 entidades, com um warmup e cinco repeticoes GPU.
- Compara exatamente o conjunto de pares da GPU com uma referencia CPU Spatial Hash.
- Gera `gpu-broadphase-results.json` por padrao; um caminho alternativo pode ser passado como primeiro argumento.

Executar:

```bash
cargo run --release --features desktop --bin gpu-broadphase
```

Ou executar `run-gpu-broadphase.bat`.

A medicao GPU ponta a ponta inclui zeragem dos contadores, dispatches, copia e readback. Nao e uma medicao isolada do tempo de shader. A referencia CPU e uma implementacao espacial e serve para validar os pares, nao como comparacao de desempenho equivalente.

## GPU-3B — Narrow phase Circle-Circle

Implementado em `src/bin/gpu_narrow_phase.rs`, mantendo GPU-3A como referencia e sem alterar os binarios anteriores.

- Executa o Spatial Hash GPU-3A para gerar os pares candidatos e consome essa lista diretamente no segundo estagio.
- A narrow phase calcula `d2 = dot(position_a - position_b, position_a - position_b)` e confirma colisao quando `d2 < (raio_a + raio_b)^2`, sem raiz quadrada.
- Raio dos agentes: 0,0045; diametro: 0,009, consistente com o tamanho da celula do broadphase.
- Grava uma flag por candidato no buffer GPU; readback e feito apenas para validar e produzir o JSON, nao ha resolucao de overlap.
- A referencia CPU valida exatamente os pares candidatos e as colisoes confirmadas.
- Testa 1.000, 10.000, 50.000 e 100.000 entidades, com um warmup e cinco repeticoes.
- Qualquer overflow de bucket ou candidatos invalida a populacao.
- JSON padrao: `gpu-narrow-phase-results.json`; caminho alternativo pode ser passado como primeiro argumento.

Executar:

```bash
cargo run --release --features desktop --bin gpu-narrow-phase
```

Ou criar/usar um launcher equivalente ao `run-gpu-broadphase.bat` apontando para `gpu-narrow-phase`.

A medicao GPU ponta a ponta inclui broadphase, narrow phase, copia e readback. A referencia CPU mede broadphase e narrow phase em etapas separadas. O prototipo ainda nao reporta o tempo isolado do shader narrow phase, pois nao usa GPU timestamp queries. Ele valida a correção e o custo do pipeline combinado; nao faz overlap resolution.

## GPU-3 — Proximas etapas

- GPU-3A: broadphase Spatial Hash implementado e validado localmente para as quatro populacoes.
- GPU-3B: narrow phase Circle-Circle implementado e validado localmente para 1.000, 10.000, 50.000 e 100.000 entidades, com pares candidatos e colisões confirmadas idênticos à referência CPU.
- GPU-3C: protótipo isolado de overlap resolution Jacobi-style implementado; aguarda CI e execução local.

## Regras metodologicas

- A branch e experimental; a main nao sera alterada.
- A implementacao CPU permanece como referencia.
- Comparacoes devem usar os mesmos estados iniciais, timestep e hardware.
- Medir separadamente custo de transferencia, execucao GPU e sincronizacao/readback.
- Nao declarar vantagem da GPU com base apenas no tempo do shader.
- Registrar adaptador, backend, driver, versao do Rust e configuracao de build junto dos resultados.
- Nao adicionar colisao ao primeiro prototipo: o primeiro objetivo e provar movimentacao e validacao numerica.

## Criterio para avancar

GPU-1 so deve ser avaliado apos execucao local, verificacao do JSON e validacao numerica aprovada para as quatro populacoes. O proximo passo e analisar os custos de transferencia e sincronizacao antes de considerar otimizacoes ou GPU-2.

## GPU-3C — Overlap resolution Jacobi-style

Implementado em `src/bin/gpu_overlap_resolution.rs`, sem alterar GPU-3A, GPU-3B ou a visualização GPU-2.

- O conjunto inicial de contatos é produzido pela referência CPU Spatial Hash + Circle-Circle. Isso isola a etapa de overlap resolution; broadphase e narrow phase não fazem parte da medição GPU-3C.
- Executa oito iterações Jacobi-style. Em cada iteração, todos os contatos calculam correções usando o mesmo snapshot de posições.
- Cada contato divide a correção de penetração igualmente entre as duas entidades, com fator de relaxamento 0,8.
- A lista fixa de contatos é convertida em uma estrutura CSR de vizinhos. Um thread por entidade percorre seus vizinhos e acumula localmente as correções inteiras em ponto fixo (escala 1.000.000); um dispatch separado aplica todas as correções simultaneamente. Essa estratégia evita contenção e dependência de atomics globais.
- O diagnóstico mantém duas referências CPU: solver por pares (cada contato atualiza os dois agentes) e solver por agente (mesma estrutura CSR da GPU). A validação principal compara CPU por agente com GPU por agente; também registra o erro entre as duas referências CPU para localizar divergências de formulação/ordem.
- CPU e GPU usam o mesmo conjunto fixo de vizinhos, oito iterações, fator de relaxamento e quantização. A tolerância absoluta continua em 0,00002; não é aumentada para mascarar divergências. A contagem de contatos ainda sobrepostos também é comparada.
- Testa 1.000, 10.000, 50.000 e 100.000 entidades, com um warmup e cinco repetições.
- O JSON registra hardware, contatos iniciais, pares ainda sobrepostos, erro par-CPU versus agente-CPU, erro agente-CPU versus GPU e tempos.
- JSON padrão: `gpu-overlap-resolution-results.json`; um caminho alternativo pode ser passado como primeiro argumento.
- Quando a validação falha, executa uma passagem diagnóstica fora do benchmark e grava `gpu-overlap-resolution-debug.json` (ou o caminho passado como segundo argumento). O arquivo registra erro máximo/médio por iteração, entidades acima da tolerância, pares ainda sobrepostos, magnitude das correções CPU/GPU, primeira entidade divergente e até 20 maiores divergências com posições e correções de ambos os lados.
- A leitura detalhada é feita após cada iteração apenas na execução diagnóstica; esses readbacks adicionais não entram nos tempos do benchmark.

Executar:

```bash
cargo run --release --features desktop --bin gpu-overlap-resolution
```

Ou executar `run-gpu-overlap-resolution.bat`. O launcher aceita o caminho do JSON de resultados como primeiro argumento e o caminho do JSON de diagnóstico como segundo argumento.

A medição CPU usa o solver por agente em CSR. A medição GPU ponta a ponta inclui upload das posições, da estrutura CSR de vizinhos, oito iterações (acumulação por entidade e aplicação) e readback. Não há GPU timestamp queries, portanto não é reportado o tempo isolado dos shaders. A lista fixa de contatos é intencional nesta etapa: a atualização da broadphase/narrow phase entre iterações será avaliada na integração posterior, não neste teste isolado.
