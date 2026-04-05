#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <mpi.h>

#define PI 3.14159265358979323846

double initialise(double x){
    if (x <= 0.5){
        return sin(4.0 * PI * x);
    }
    else{
        return 0.0;
    }
}

int main(int argc, char** argv){

    int size, rank;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::ofstream file("phi_mpi_QUICK.dat");
    std::ofstream file_exact("phi_exact_mpi_QUICK.dat");

    double start_time = MPI_Wtime();

    int L = 2;
    int T = 1;

    double c = 1.0;

    double delta_x = 0.0005;
    double delta_t = 0.0005;

    double lambda = (c * delta_t) / delta_x;

    int Nx = static_cast<int>(L / delta_x);
    int Nt = static_cast<int>(T / delta_t);

    // localising the domain
    int local_Nx = Nx / size;
    int start = rank * local_Nx;
    int end   = start + local_Nx - 1;

    
    if (rank == size - 1)
        local_Nx += Nx % size; // add the what ever is remaining if P/N is not divisible

    
    // ghost cells
    std::vector<double> u_prev(local_Nx + 4); // 2 from previous, 1 for the next
    std::vector<double> u_curr(local_Nx + 4);
    std::vector<std::vector<double>> u_all(Nt+1, std::vector<double>(Nx));

    // Initialize
    for (int i = 0; i < local_Nx; i++) {
        u_prev[i + 2] = initialise((start + i) * delta_x); // + 2 because we are updating the local u_prev and not the previous ghost cells
    }

    for (int j = 0; j <= Nt; j++)
    {

        MPI_Status status;

        if (rank > 0){
            // LEFT exchange
            MPI_Sendrecv(
                &u_prev[2], 2, MPI_DOUBLE, rank - 1, 0,   // send first 2 real
                &u_prev[0], 2, MPI_DOUBLE, rank - 1, 0,   // recv into left ghosts
                MPI_COMM_WORLD, &status
            );
        }else {
            // boundary condition
            u_prev[0] = 0.0;
            u_prev[1] = 0.0;
        }

        if (rank < size - 1){
            // RIGHT exchange
            MPI_Sendrecv(
                &u_prev[local_Nx],     2, MPI_DOUBLE, rank + 1, 0,   // send last 2 real
                &u_prev[local_Nx + 2], 2, MPI_DOUBLE, rank + 1, 0,   // recv into left ghosts
                MPI_COMM_WORLD, &status
            );
        }else {
            // boundary condition
            u_prev[local_Nx + 2] = 0;
            u_prev[local_Nx + 3] = 0;
        }
        

        for (int i = 2; i < local_Nx + 2; i++)
        {
            if (i < 4 || i > local_Nx + 1) // near boundary → fallback scheme
            {
                u_curr[i] = u_prev[i] - lambda * (u_prev[i] - u_prev[i-1]);
            }
            else
            {
                double F_iphalf = (3.0/8.0)*u_prev[i+1] + (6.0/8.0)*u_prev[i] - (1.0/8.0)*u_prev[i-1];
                double F_imhalf = (3.0/8.0)*u_prev[i] + (6.0/8.0)*u_prev[i-1] - (1.0/8.0)*u_prev[i-2];
                u_curr[i] = u_prev[i] - lambda * (F_iphalf - F_imhalf);
            }
        }
        std::swap(u_prev, u_curr);

        MPI_Gather(&u_prev[2], local_Nx, MPI_DOUBLE, u_all[j].data(), local_Nx, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        
    }

    double end_time = MPI_Wtime();
    if (rank == 0){std::cout << (end_time - start_time) * 1000.0 << std::endl;}


    // exact solution
    if (rank == 0){
        // saving
        for (int j = 0; j <= Nt; j++){
            for (int i = 0; i <= Nx; i++){
                double x = i * delta_x;
                file << u_all[j][i] << " ";
            }
            file << "\n";
        }

        file.close();
        
        std::vector<std::vector<double>> u_exact(Nx+1, std::vector<double>(Nt+1));

        for (int j = 0; j <= Nt; j++)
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

        // saving
        for (int j = 0; j <= Nt; j++){
            for (int i = 0; i <= Nx; i++){
                double x = i * delta_x;
                file_exact << u_exact[i][j] << " ";
            }
            file_exact << "\n";
        }
        file_exact.close();
    }
    MPI_Finalize();

    return 0;

}