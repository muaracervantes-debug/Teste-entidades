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

## Escopo por etapas

### GPU-0 — Validacao do ambiente

O primeiro utilitario foi adicionado em `src/bin/gpu_probe.rs`. Para compilar e executar em uma maquina com drivers instalados:

```bash
cargo run --release --features desktop --bin gpu-probe
```

O comando lista os adaptadores, seleciona o de maior desempenho, cria um device, executa um compute shader que transforma `41` em `42` e faz readback para validar o resultado. A execucao exige um adaptador acessivel; a compilacao pode ser feita sem executar o probe.

1. Enumerar adaptadores disponiveis via wgpu.
2. Registrar nome, fabricante, tipo de dispositivo, backend e limites relevantes.
3. Criar um device e executar um compute shader minimo.
4. Ler de volta um pequeno resultado para confirmar que o trabalho foi executado na GPU.
5. Tratar ausencia de adaptador ou falha de inicializacao como diagnostico claro, sem quebrar os testes CPU.

### GPU-1 — Movimento de entidades

- Representar cada entidade em um layout de memoria compativel entre Rust e WGSL.
- Inicializar dados deterministas para comparacao.
- Executar integracao simples de posicao na GPU.
- Testar 1.000, 10.000, 50.000 e 100.000 entidades.
- Validar alguns resultados contra a mesma integracao executada na CPU.
- Medir separadamente upload, dispatch, readback e tempo total. Nao comparar apenas o tempo do shader se houver custo de transferencia.

### GPU-2 — Visualizacao

- Usar winit + wgpu para abrir uma janela.
- Renderizar entidades por instancing ou outra abordagem em lote.
- Manter a renderizacao fora do benchmark headless de colisao.

### GPU-3 — Colisoes

- Investigar broadphase, narrow phase e overlap resolution em GPU.
- So implementar depois de validar movimento e layout de dados.
- Comparar qualidade e determinismo com os algoritmos CPU existentes.

## Regras metodologicas

- A branch e experimental; a main nao sera alterada.
- A implementacao CPU permanece como referencia.
- Comparacoes devem usar os mesmos estados iniciais, timestep e hardware.
- Medir separadamente custo de transferencia, execucao GPU e sincronizacao/readback.
- Nao declarar vantagem da GPU com base apenas no tempo do shader.
- Registrar adaptador, backend, driver, versao do Rust e configuracao de build junto dos resultados.
- Nao adicionar colisao ao primeiro prototipo: o primeiro objetivo e provar movimentacao e validacao numerica.

## Criterio para avancar

A etapa GPU-0 precisa compilar e executar em um computador com adaptador compativel. A etapa GPU-1 so avanca quando os resultados GPU forem validados contra a CPU e as medicoes incluirem os custos de transferencia e sincronizacao.
