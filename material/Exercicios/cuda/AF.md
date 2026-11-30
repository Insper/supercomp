
## **Questão 1 - Otimizações em GPU (6,0 pontos)**

O laboratório de Redes e Supercomp do Insper usa os dados de uma rede de sensores espalhados pela zona metropolitana de São Paulo para acompanhar a poluição da cidade. A aplicação gera dois resultados independentes a cada rodada de processamento.

O primeiro resultado mostra a contribuição acumulada das medições de poluição. Para cada posição no vetor de medições, a aplicação soma os valores desde o primeiro sensor até aquela posição e divide essa soma pelo total de todas as medições. 

O segundo resultado é uma matriz de valores ajustados pelo modelo climático. A matriz `A` contém os valores de entrada do modelo, e a matriz `B` contém seus coeficientes. Para obter cada elemento de `C`, a aplicação combina os valores de uma linha de `A` com os de uma coluna de `B`.

Ao final, a aplicação exibe as últimas dez somas acumuladas, os últimos dez valores normalizados, três elementos de referência da matriz `C` e o tempo total de processamento.

No Cluster Franky o resultado do código base é esse:

```bash
[liciascl@head-node AF]$ srun --partition=pluton_cpu --mem=4G ./base1
N = 7654321
M = 1024

Últimos 10 valores do scan:
[ 5.807565858e+13 5.807567536e+13 5.807569214e+13 5.807570892e+13 5.807572569e+13 5.807574247e+13 5.807575925e+13 5.807577602e+13 5.80757928e+13 5.807580958e+13 ]

Últimos 10 valores normalizados:
[ 0.9999973774 0.9999976754 0.9999979734 0.9999982715 0.9999985695 0.9999988675 0.9999991059 0.999999404 0.999999702 1 ]

C[0][0] = 1085.020855
C[M/2][M/2] = 1087.64092
C[M-1][M-1] = 1139.199449

Tempo total CPU: 9.095571949 Segundos
```

!!! Tip "Para diminuir a complexidade computacional nos seus testes"
    Você pode diminuir o valor de **M** para facilitar a sua vida na elaboração da sua solução, mas não esqueça de voltar os valores padrão do exercício na hora de entregar a sua resposta. **N = 7654321 e M = 1024**


### Rúbrica de avaliação GPU

| Pontuação | Critério | Evidência esperada |
|---:|---|---|
| 0.5 | Execução síncrona em GPU | Pelo menos uma função foi portada corretamente para ser executada de forma síncrona em GPU. |
| 3 | Execução assíncrona em GPU | As duas funções produzem resultados corretos com streams, transferências assíncronas e memória *pinned*. As dependências são respeitadas e o programa permite a sobreposição de operações independentes. |
| +1 | Scan inclusivo | O scan produz as somas acumuladas corretas, e seu último elemento é usado na normalização em GPU. |
| +2 | Tiling | O cálculo de `C` usa memória compartilhada, com carregamento cooperativo, reutilização dos dados, sincronização correta e tratamento de blocos parciais. |


!!! warning "As pontuações por execução síncrona e assíncrona não se somam"
    Se você entregar as duas versões, será considerada apenas a de maior pontuação.
    Os pontos de scan e tiling são acumulativos com os da versão considerada (síncrona ou assíncrona).
    A nota máxima é de **3,5 pontos** para execução síncrona e de **6,0 pontos** para execução assíncrona.


??? Note "Código Base"
    ```cpp
    #include <algorithm>
    #include <chrono>
    #include <cmath>
    #include <cstddef>
    #include <iomanip>
    #include <iostream>
    #include <vector>

    using namespace std;

    // Calcula a saída do modelo climático. Para cada par formado por uma
    // linha de A e uma coluna de B, aplica a expressão do modelo a cada
    // produto intermediário e armazena a soma em C[i][j].
    void multiplicacaoCPU(
        const vector<double>& A,
        const vector<double>& B,
        vector<double>& C,
        int M
    ) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < M; ++j) {
                double soma = 0.0;

                for (int k = 0; k < M; ++k) {
                    // As matrizes são armazenadas por linhas.
                    const double a = A[i * M + k];
                    const double b = B[k * M + j];
                    const double val = a * b;

                    soma += val * sin(val) + cos(val);
                }

                C[i * M + j] = soma;
            }
        }
    }

    int main() {
        const size_t N = 7654321;
        const int M = 1024;

        vector<float> v(N);
        vector<float> prefix(N);
        vector<float> normalizado(N);

        vector<double> A(M * M);
        vector<double> B(M * M);
        vector<double> C(M * M, 0.0);

        // Gera medições positivas e crescentes para os sensores.
        for (size_t i = 0; i < N; ++i) {
            v[i] = static_cast<float>((i + 1) * 2);
        }

        // Gera entradas e coeficientes reproduzíveis para o modelo climático.
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < M; ++j) {
                const int idx = i * M + j;
                A[idx] = sin(i + j);
                B[idx] = cos(i - j);
            }
        }

        // Mede as duas rotinas sem incluir a inicialização ou a impressão.
        const auto inicio = chrono::steady_clock::now();

        // Scan inclusivo sequencial. Cada posição inclui a medição atual
        // e todas as medições anteriores.
        prefix[0] = v[0];
        for (size_t i = 1; i < N; ++i) {
            prefix[i] = prefix[i - 1] + v[i];
        }

        // O último prefixo é a soma de todas as medições. A saída
        // normalizada é armazenada separadamente para preservar os prefixos.
        const float total = prefix.back();
        for (size_t i = 0; i < N; ++i) {
            normalizado[i] = prefix[i] / total;
        }

        // A rotina climática usa apenas A e B. Ela pode ser executada
        // independentemente do processamento do vetor de sensores.
        multiplicacaoCPU(A, B, C, M);

        const auto fim = chrono::steady_clock::now();
        const double tempoSegundos = chrono::duration<double>(fim - inicio).count();

        cout << setprecision(10);
        cout << "N = " << N << '\n';
        cout << "M = " << M << '\n';

        // Para N menor que 10, exibe todos os valores disponíveis.
        const size_t quantidadeExibida = min(N, size_t{10});

        cout << "\nÚltimos " << quantidadeExibida << " valores do scan:\n[ ";
        for (size_t i = N - quantidadeExibida; i < N; ++i) {
            cout << prefix[i] << ' ';
        }
        cout << "]\n";

        cout << "\nÚltimos " << quantidadeExibida << " valores normalizados:\n[ ";
        for (size_t i = N - quantidadeExibida; i < N; ++i) {
            cout << normalizado[i] << ' ';
        }
        cout << "]\n";

        // Exibe a primeira posição, uma posição central e a última posição
        // da matriz de saída para conferência.
        cout << "\nC[0][0] = " << C[0] << '\n';
        cout << "C[M/2][M/2] = " << C[(M / 2) * M + M / 2] << '\n';
        cout << "C[M-1][M-1] = " << C[(M - 1) * M + M - 1] << '\n';

        cout << "\nTempo total CPU: " << tempoSegundos << " Segundos \n";
        return 0;
    }
    ```


## **Questão 2 - Distribuição de tarefas com MPI (2,0 pontos)**

Uma rede de sensores mede a intensidade da poluição em diferentes pontos de uma cidade. As medições são armazenadas em um vetor na ordem em que os sensores aparecem ao longo de uma rota de monitoramento. Para cada sensor, a aplicação calcula a soma das medições desde o início da rota até aquele ponto.

O código-base usa comunicação coletiva para distribuir as medições, calcular cada bloco e reunir o resultado. Reescreva essas etapas com **comunicação ponto a ponto não bloqueante**.

**O código base executado no Cluster Franky apresenta este resultado, quando atende a rúbrica sobre o SLURM:**
```bash
Somas acumuladas: 1 3 6 10 15 21 28 36 45 55 66 78 91 105 120 136
Soma total = 136
```

## Rubrica de avaliação MPI

| Pontuação | Critério | Evidência esperada |
|---:|---|---|
| **0** | Implementação inválida | Não utiliza comunicação ponto a ponto ou a solução não produz um resultado correto. |
| **0.5** | Implementação parcial | Pelo menos uma etapa funciona corretamente com comunicação ponto a ponto, mas a solução ainda mantem comunicação coletiva em algum ponto do código. |
| **1** | Implementação completa | A solução usa apenas comunicação ponto a ponto não bloqueante e garante o resultado correto da aplicação. |
| **+1** | Slurm no Cluster Franky | O arquivo Slurm configura a execução na partição `pluton_cpu` com **3 nós e 3 tarefas MPI**, sendo **uma tarefa por nó**. |

!!! Tip "O ponto de Slurm é independente da nota de MPI"
    Você pode usar o código base fornecido para montar o arquivo SLURM correto, conforme solicitado pela rúbrica,se a configuração atender a esse critério, você recebe **1 ponto**, mesmo que sua implementação MPI esteja incompleta ou incorreta.


??? Note "Código Base" 
    ```cpp
    #include <mpi.h>
    #include <iostream>
    #include <map>
    #include <string>
    #include <vector>

    using namespace std;

    int main(int argc, char** argv) {
        MPI_Init(&argc, &argv);

        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        const int tam_local = 4;
        const int total_distribuido = tam_local * size;

        // Reúne os nomes dos nós para conferir a configuração da execução.
        char nome_no[MPI_MAX_PROCESSOR_NAME] = {};
        int tamanho_nome;
        MPI_Get_processor_name(nome_no, &tamanho_nome);

        vector<char> nomes;
        vector<int> medicoes;
        vector<int> acumulado_global;

        if (rank == 0) {
            nomes.resize(size * MPI_MAX_PROCESSOR_NAME);
        }

        MPI_Gather(nome_no, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                nomes.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                0, MPI_COMM_WORLD);

        if (rank == 0) {
            map<string, int> tarefas_por_no;
            for (int p = 0; p < size; ++p) {
                ++tarefas_por_no[nomes.data() + p * MPI_MAX_PROCESSOR_NAME];
            }

            // organiza os dados para dividir o trabalho entre os nós depois.
            const int quantidade_nos = static_cast<int>(tarefas_por_no.size());
            const int N = total_distribuido + quantidade_nos + 1;

            medicoes.resize(N);
            acumulado_global.resize(N);

            for (int i = 0; i < N; ++i) {
                medicoes[i] = i + 1;
            }

            cout << "Nós em uso: " << quantidade_nos << '\n';
            cout << "Tarefas MPI: " << size << '\n';
            for (const auto& [no, tarefas] : tarefas_por_no) {
                cout << no << " — tarefas MPI: " << tarefas << '\n';
            }
            cout << "Medições: " << N << '\n';
        }

        // Distribui os dados para os nós.
        vector<int> local(tam_local);
        MPI_Scatter(medicoes.data(), tam_local, MPI_INT,
                    local.data(), tam_local, MPI_INT, 0, MPI_COMM_WORLD);

        // Calcula os valores locais.
        for (int i = 1; i < tam_local; ++i) {
            local[i] += local[i - 1];
        }

        // envia os valores calculados pelos nós.
        MPI_Gather(local.data(), tam_local, MPI_INT,
                acumulado_global.data(), tam_local, MPI_INT,
                0, MPI_COMM_WORLD);

        if (rank == 0) {
            // Soma ao bloco atual o total das medições dos blocos anteriores.
            int soma = 0;
            for (int inicio = 0; inicio < total_distribuido; inicio += tam_local) {
                const int fim = inicio + tam_local;
                for (int i = inicio; i < fim; ++i) {
                    acumulado_global[i] += soma;
                }
                soma = acumulado_global[fim - 1];
            }

            // Completa os calculos das medições que sobraram para o rank 0.
            for (size_t i = total_distribuido; i < medicoes.size(); ++i) {
                soma += medicoes[i];
                acumulado_global[i] = soma;
            }

            cout << "Somas acumuladas:";
            for (int valor : acumulado_global) {
                cout << ' ' << valor;
            }
            cout << "\nSoma total = " << soma << '\n';
        }

        MPI_Finalize();
        return 0;
    }
    ```