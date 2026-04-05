#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <chrono>

#define PI 3.14159265358979323846

int main(){
    std::ofstream file("phi_poission_serial.dat");

    // Start the timer
    auto start = std::chrono::steady_clock::now();


    int x_l = -1;
    int x_r = 1;
    int y_l = -1;
    int y_r = 1;

    double dx = 0.01;
    double dy = 0.01;

    int Nx = static_cast<int>((x_r - x_l)/dx) + 1;
    int Ny = static_cast<int>((y_r - y_l)/dy) + 1;

    std::vector<std::vector<double>> phi(Nx, std::vector<double>(Ny, 0.0));
    std::vector<std::vector<double>> phi_master(Nx, std::vector<double>(Ny, 0.0));
    std::vector<std::vector<double>> phi_old = phi;

    int max_iter = 10000;
    double tol = 1e-3;

    for (int iter = 0; iter < max_iter; iter++){
        phi_old = phi;
        for (int i = 1; i < Nx-1; i++){
        
            for (int j = 1; j < Ny-1; j++){
        
                double x = x_l + i*dx;
                double y = y_l + j*dy;

                double q = x*x + y*y;
                phi[i][j] = 0.25 * (
                    phi_old[i+1][j] +
                    phi_old[i-1][j] +
                    phi_old[i][j+1] +
                    phi_old[i][j-1]
                ) + (dx*dx/4.0) * q;

            }
        }
        // LEFT BC
        for (int j = 0; j < Ny; j++) {
            double y = y_l + j*dy;
            phi[0][j] = sin(2*PI*y);
        }

        // TOP & BOTTOM
        for (int i = 0; i < Nx; i++) {
            phi[i][0] = 0.0;
            phi[i][Ny-1] = 0.0;
        }

        // RIGHT BC (Neumann)
        for (int j = 0; j < Ny; j++) {
            phi[Nx-1][j] = (4*phi[Nx-2][j] - phi[Nx-3][j]) / 3.0;
        }

        // convergence check
        double err = 0.0;
        for (int i = 0; i < Nx; i++) {
            for (int j = 0; j < Ny; j++) {
                err += std::pow(phi[i][j] - phi_old[i][j], 2);
            }
        }
        err = std::sqrt(err);

        if (err < tol) {
            std::cout << "Converged in " << iter << "\n";
            break;
        }
    }
    // Stop the timer
    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Time elapsed: " << duration.count() << " ms" << std::endl;

    // saving
    for (int i = 0; i < Nx; i++){
        for (int j = 0; j < Ny; j++){
            file << phi[i][j] << " ";
        }
        file << "\n";
    }
    file.close();


    return 0;
}