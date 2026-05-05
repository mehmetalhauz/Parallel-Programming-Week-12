#include <iostream>
#include <vector>
#include <limits>
#include <cuda_runtime.h>

using namespace std;

#define INF 2147483647 // Sonsuz (Integer Maksimum Değeri)

// ==============================================================================
// CUDA KERNEL: Paralel BFS (Breadth-First Search)
// ==============================================================================
__global__ void bfs_kernel(int* row_ptr, int* col_ind, int* distance, int num_nodes, int current_level, bool* global_continue_flag) {
    // Global thread indeksini (işlenecek düğüm/node) hesapla
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    
    // İPUCU 3: Shared Memory Optimizasyonu
    // Her thread'in global flag'e yazmasını engellemek için paylaşılan bellek kullanıyoruz.
    __shared__ bool block_continue_flag;
    if (threadIdx.x == 0) {
        block_continue_flag = false;
    }
    __syncthreads(); // Tüm thread'ler shared değişkenin sıfırlanmasını beklesin

    // Sadece mevcut seviyedeki (Frontier) düğümleri işle
    if (u < num_nodes && distance[u] == current_level) {
        int start_edge = row_ptr[u];
        int end_edge = row_ptr[u+1];
        int new_dist = current_level + 1;

        // İPUCU 2: Divergence (Sapma)
        // Bazı düğümlerin komşusu çok, bazılarının azdır. Bu for döngüsü warp divergence yaratır.
        // Düğümleri seviye seviye işleyerek (Level-Synchronous BFS) bu etkiyi bir nebze kontrol altında tutuyoruz.
        for (int i = start_edge; i < end_edge; i++) {
            int v = col_ind[i]; // Komşu düğüm

            // İPUCU 1: Atomik Fonksiyon (atomicMin)
            // Eğer yeni yol (new_dist), komşunun mevcut yolundan kısaysa güncelle.
            // atomicMin eski değeri döndürür.
            int old_dist = atomicMin(&distance[v], new_dist);
            
            // Eğer gerçekten bir güncelleme yaptıysak, bir sonraki seviye için döngü devam etmeli
            if (new_dist < old_dist) {
                block_continue_flag = true; 
            }
        }
    }
    __syncthreads(); // Block içindeki tüm thread'lerin işini bitirmesini bekle

    // Shared bellekten global belleğe tek bir yazma işlemi (Trafiği azaltma)
    if (threadIdx.x == 0 && block_continue_flag) {
        *global_continue_flag = true;
    }
}

// ==============================================================================
// ANA PROGRAM (HOST)
// ==============================================================================
int main() {
    cout << "CUDA BFS Ag Analizi Basliyor..." << endl;

    // Örnek Bir Sosyal Ağ Grafı (6 Düğüm)
    // 0 -> 1, 2
    // 1 -> 3, 4
    // 2 -> 4
    // 3 -> 5
    // 4 -> 5
    int num_nodes = 6;
    int num_edges = 7;

    // CSR Formatında Graf Temsili
    int h_row_ptr[] = {0, 2, 4, 5, 6, 7, 7}; // Her düğümün başlangıç indeksi
    int h_col_ind[] = {1, 2, 3, 4, 4, 5, 5}; // Hedef düğümler

    // Mesafe (Distance) Dizisini Oluşturma ve Başlangıç Ataması
    int h_distance[num_nodes];
    int start_node = 0;
    for (int i = 0; i < num_nodes; i++) {
        h_distance[i] = INF; // Görev 2: Başlangıç hariç tüm düğümlere sonsuz (INF) ata
    }
    h_distance[start_node] = 0; // Başlangıç düğümünün mesafesi 0'dır

    // Device (GPU) Bellek Tahsisleri
    int *d_row_ptr, *d_col_ind, *d_distance;
    bool *d_continue_flag;

    cudaMalloc((void**)&d_row_ptr, (num_nodes + 1) * sizeof(int));
    cudaMalloc((void**)&d_col_ind, num_edges * sizeof(int));
    cudaMalloc((void**)&d_distance, num_nodes * sizeof(int));
    cudaMalloc((void**)&d_continue_flag, sizeof(bool));

    // Verileri Host'tan Device'a (RAM'den GPU'ya) Kopyalama
    cudaMemcpy(d_row_ptr, h_row_ptr, (num_nodes + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_ind, h_col_ind, num_edges * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_distance, h_distance, num_nodes * sizeof(int), cudaMemcpyHostToDevice);

    // BFS Döngüsü Değişkenleri
    int current_level = 0;
    bool h_continue_flag = true;
    
    // Grid ve Block Ayarları
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_nodes + threadsPerBlock - 1) / threadsPerBlock;

    cout << "GPU uzerinde hesaplama basladi..." << endl;

    // BFS İterasyonu (Frontier kalmayana kadar devam et)
    while (h_continue_flag) {
        h_continue_flag = false; // Varsayılan olarak duracakmışız gibi farz et
        
        // Flag'i GPU'ya gönder
        cudaMemcpy(d_continue_flag, &h_continue_flag, sizeof(bool), cudaMemcpyHostToDevice);

        // Kernel'i çalıştır (Görev 3 & 4)
        bfs_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_row_ptr, d_col_ind, d_distance, num_nodes, current_level, d_continue_flag);
        cudaDeviceSynchronize();

        // Sonucu CPU'ya geri çek. Eğer kernel içinde yeni bir düğüm bulunduysa bu True dönecektir.
        cudaMemcpy(&h_continue_flag, d_continue_flag, sizeof(bool), cudaMemcpyDeviceToHost);

        current_level++; // Bir sonraki "six degrees of separation" seviyesine geç
    }

    // Nihai Mesafe Dizisini GPU'dan CPU'ya Geri Çekme
    cudaMemcpy(h_distance, d_distance, num_nodes * sizeof(int), cudaMemcpyDeviceToHost);

    // Sonuçları Yazdır
    cout << "\n--- En Kisa Mesafe (Shortest Path) Sonuclari ---" << endl;
    cout << "Baslangic Dugumu: " << start_node << "\n\n";
    for (int i = 0; i < num_nodes; i++) {
        if (h_distance[i] == INF) {
            cout << "Dugum " << i << ": Ulasilamaz (Sonsuz)" << endl;
        } else {
            cout << "Dugum " << i << ": " << h_distance[i] << " adim uzakta." << endl;
        }
    }

    // Belleği Temizleme
    cudaFree(d_row_ptr);
    cudaFree(d_col_ind);
    cudaFree(d_distance);
    cudaFree(d_continue_flag);

    return 0;
}