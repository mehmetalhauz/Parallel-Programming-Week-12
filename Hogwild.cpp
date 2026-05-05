#include <iostream>
#include <vector>
#include <random>
#include <omp.h>
#include <chrono>

using namespace std;
using namespace std::chrono;

// Sabitler (Problem Tanımına Göre)
const int W_SIZE = 1000000;      // 10^6 Ağırlık vektörü boyutu
const int NUM_UPDATES = 5000000; // Çakışma yaratmak için 5 milyon gradyan güncellemesi
const float LEARNING_RATE = 0.01f;

// Gradyan güncellemesini temsil eden yapı
struct Gradient {
    int index;
    float value;
};

int main() {
    cout << "Hogwild! Asenkron Gradyan Inisi Similasyonu Basliyor...\n";
    cout << "Agirlik (W) Boyutu: " << W_SIZE << "\n";
    cout << "Guncelleme (G) Sayisi: " << NUM_UPDATES << "\n";
    cout << "Kullanilan Is Parcacigi (Thread) Sayisi: " << omp_get_max_threads() << "\n\n";

    // Ağırlık vektörleri (Testler arası sıfırlamak için iki tane oluşturuyoruz)
    vector<float> W_critical(W_SIZE, 0.0f);
    vector<float> W_atomic(W_SIZE, 0.0f);

    // Rastgele gradyanlar ve hedef indeksler oluşturuluyor
    vector<Gradient> G(NUM_UPDATES);
    
    // Veri hazırlığı (Bu kısım paralel değil, sadece test verisi üretiyoruz)
    mt19937 rng(42); // Sabit seed (tekrarlanabilirlik için)
    uniform_int_distribution<int> dist_idx(0, W_SIZE - 1);
    uniform_real_distribution<float> dist_grad(-1.0f, 1.0f);

    for (int i = 0; i < NUM_UPDATES; ++i) {
        G[i].index = dist_idx(rng);
        G[i].value = dist_grad(rng);
    }

    // ====================================================================
    // TEST 1: #pragma omp critical KULLANIMI (YAVAŞ OLAN YÖNTEM)
    // ====================================================================
    cout << "Test 1: '#pragma omp critical' ile guncelleme yapiliyor..." << endl;
    auto start_crit = high_resolution_clock::now();

    #pragma omp parallel for
    for (int i = 0; i < NUM_UPDATES; ++i) {
        int idx = G[i].index;
        float grad = G[i].value;

        // Critical: Sadece tek bir thread bu bloğa girebilir (Darboğaz yaratır)
        #pragma omp critical
        {
            W_critical[idx] = W_critical[idx] - (LEARNING_RATE * grad);
        }
    }

    auto end_crit = high_resolution_clock::now();
    duration<double> diff_crit = end_crit - start_crit;
    cout << "Critical Sure: " << diff_crit.count() << " saniye\n\n";

    // ====================================================================
    // TEST 2: #pragma omp atomic update KULLANIMI (HIZLI/HOGWILD YÖNTEMİ)
    // ====================================================================
    cout << "Test 2: '#pragma omp atomic update' ile guncelleme yapiliyor..." << endl;
    auto start_atom = high_resolution_clock::now();

    #pragma omp parallel for
    for (int i = 0; i < NUM_UPDATES; ++i) {
        int idx = G[i].index;
        float grad = G[i].value;
        float update_val = LEARNING_RATE * grad;

        // Atomic: Donanım seviyesinde kilit atar, sadece ilgili hafıza hücresini kilitler.
        #pragma omp atomic update
        W_atomic[idx] -= update_val;
    }

    auto end_atom = high_resolution_clock::now();
    duration<double> diff_atom = end_atom - start_atom;
    cout << "Atomic Sure: " << diff_atom.count() << " saniye\n\n";

    // Sonucları Karsilastirma
    cout << "--- SONUCLAR ---\n";
    cout << "Hizlanma (Speedup): Atomic yontem, Critical yontemden yaklasik " 
         << diff_crit.count() / diff_atom.count() << " kat daha hizli!\n";

    return 0;
}