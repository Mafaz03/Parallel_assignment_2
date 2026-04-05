#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <chrono>

#define PI 3.14159265358979323846

void initialise(std::vector<std::vector<double>>  &u, double delta_x){
    for (size_t i = 0; i < u.size(); i++)
    {
        double x = delta_x * i;
        if (x <= 0.5){
            u[i][0] = sin(4.0 * PI * x);
        }
        else{
            u[i][0] = 0;
        }
    }
}

int main(){

    std::ofstream file("phi_serial_QUICK.dat");
    std::ofstream file_exact("phi_exact.dat");

    // Start the timer
    auto start = std::chrono::steady_clock::now();


    int L = 2;
    int T = 1;

    double c = 1.0;

    double delta_x = 0.002;
    double delta_t = 0.0001;

    double lambda = (c * delta_t) / delta_x;

    int Nx = static_cast<int>(L / delta_x);
    int Nt = static_cast<int>(T / delta_t);

    std::vector<std::vector<double>> u(Nx+1, std::vector<double>(Nt+1));
    // std::vector<std::vector<int>> u_next(Nx+1, std::vector<int>(Nt));

    initialise(u, delta_x);

    for (int j = 1; j <= Nt; j++)
    {
        u[0][j] = 0;
        u[Nx][j] = 0;

        for (int i = 1; i < Nx; i++)
        {
            
            if (i < 2 || i > Nx - 2) // cant apply QUICK so we apply Second order upwind
                u[i][j] = u[i][j-1] - lambda * (u[i][j-1] - u[i-1][j-1]);
            else
            {
                // u[i][j] = u[i][j-1] - lambda * (((3.0/8.0) * u[i][j-1]) + ((7.0/8.0) * u[i-1][j-1]) + ((1.0/8.0) * u[i-2][j-1]) + ((3.0/8.0) * u[i+1][j-1]));
                double F_iphalf = (3.0/8.0)*u[i+1][j-1] + (6.0/8.0)*u[i][j-1] - (1.0/8.0)*u[i-1][j-1];
                double F_imhalf = (3.0/8.0)*u[i][j-1] + (6.0/8.0)*u[i-1][j-1] - (1.0/8.0)*u[i-2][j-1];
                u[i][j] = u[i][j-1] - lambda * (F_iphalf - F_imhalf);
            }
        }
    }

    // saving
    for (int j = 0; j <= Nt; j++){
        for (int i = 0; i <= Nx; i++){
            double x = i * delta_x;
            file << u[i][j] << " ";
        }
        file << "\n";
    }

    file.close();

    // exact solution
    std::vector<std::vector<double>> u_exact(Nx+1, std::vector<double>(Nt+1));
    initialise(u_exact, delta_x);

    for (int j = 1; j <= Nt; j++)
    {
        double t = j * delta_t;

        u_exact[0][j] = 0.0;
        u_exact[Nx][j] = 0.0;

        for (int i = 1; i < Nx; i++)
        { 
            double x = i * delta_x;
            double x_shift = x - c * t;

            if (x_shift >= 0.0 && x_shift <= 0.5)
                u_exact[i][j] = sin(4.0 * PI * x_shift);
            else
                u_exact[i][j] = 0.0;
        }
    }

    // Stop the timer
    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Time elapsed: " << duration.count() << " ms" << std::endl;

    // saving
    for (int j = 0; j <= Nt; j++){
        for (int i = 0; i <= Nx; i++){
            double x = i * delta_x;
            file_exact << u_exact[i][j] << " ";
        }
        file_exact << "\n";
    }
    file_exact.close();

    return 0;

}