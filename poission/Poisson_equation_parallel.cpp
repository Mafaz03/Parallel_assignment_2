#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <mpi.h>

#define PI 3.14159265358979323846

int main(int argc, char** argv){
    
    int x_l = -1;
    int x_r = 1;
    int y_l = -1;
    int y_r = 1;

    double dx = 0.01;
    double dy = 0.01;

    int Nx = static_cast<int>((x_r - x_l)/dx) + 1;
    int Ny = static_cast<int>((y_r - y_l)/dy) + 1;

    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double start_time = MPI_Wtime();

    int local_Nx;
    int start;
    int end ;

    int base = Nx / size;
    int extra = Nx % size;

    if (rank < extra) {
        local_Nx = base + 1;
        start = rank * local_Nx;
    } else {
        local_Nx = base;
        start = rank * local_Nx + extra;
    }

    std::vector<std::vector<double>> phi(local_Nx + 2, std::vector<double>(Ny, 0.0));  // +2 as we need 2 ghost cells
    std::vector<std::vector<double>> phi_old = phi;


    int max_iter = 10000;
    double tol = 1e-3;

    for (int iter = 0; iter < max_iter; iter++){

        int left  = (rank == 0) ? MPI_PROC_NULL : rank - 1;
        int right = (rank == size-1) ? MPI_PROC_NULL : rank + 1;

        // send right to next rank's prev left
        MPI_Sendrecv(phi_old[local_Nx].data(), Ny, MPI_DOUBLE, right, 0,
                    phi_old[0].data(),         Ny, MPI_DOUBLE, left, 0,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // send left to prev rank's prev right
        MPI_Sendrecv(phi_old[1].data()        , Ny, MPI_DOUBLE, left, 1,
                    phi_old[local_Nx+1].data(), Ny, MPI_DOUBLE, right, 1,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for (int j = 1; j <= Ny-2; j++)
            for (int i = 1; i <= local_Nx; i++){
        
                double x = x_l + (start + i - 1)*dx;
                double y = y_l + j*dy;

                double q = x*x + y*y;
                phi[i][j] = 0.25 * (
                    phi_old[i+1][j] +
                    phi_old[i-1][j] +
                    phi_old[i][j+1] +
                    phi_old[i][j-1]
                ) + (dx*dx/4.0) * q;

            }
        
        // LEFT BC
        if (rank == 0){
            for (int j = 0; j < Ny; j++) {
                double y = y_l + j*dy;
                phi[1][j] = sin(2*PI*y);
            }
        }

        // TOP & BOTTOM
        for (int i = 0; i < local_Nx+2; i++) {
            phi[i][0] = 0.0;
            phi[i][Ny-1] = 0.0;
        }

        // RIGHT BC (Neumann)
        if (rank == size-1){
            for (int j = 0; j < Ny; j++) {
                phi[local_Nx][j] = (4*phi[local_Nx-1][j] - phi[local_Nx-2][j]) / 3.0;
            }
        }

        // convergence check, L2 norm
        double local_err = 0.0;
        for (int j = 0; j < Ny; j++){
            for (int i = 1; i <= local_Nx; i++) {
                local_err += (std::pow(phi[i][j] - phi_old[i][j], 2));
            }
        }

        
        double global_err;

        MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        global_err = std::sqrt(global_err);
        if (global_err < tol) {
            if (rank == 0) printf("rank: %d | Global error achieved in %d iterations\n", rank, iter);
            break;
        }

        phi_old = phi;
    
    }

    // flat each phi
    int local_size = local_Nx * Ny;
    std::vector<double> phi_flat(local_size);
    int idx = 0;
     for (int i = 1; i <= local_Nx; i++){
        for (int j = 0; j < Ny; j++){
            phi_flat[idx] = phi[i][j];
            idx += 1;
        }
    }

    // gather the local size of each rank
    std::vector<int> sizes(size);
    MPI_Gather(&local_size, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> displacements(size);
    if (rank == 0){
        displacements[0] = 0;
        for (int i = 1; i < size; i++){
            displacements[i] = displacements[i-1] + sizes[i-1];
        }
    }

    std::vector<double> phi_master(Nx * Ny);
    MPI_Gatherv(phi_flat.data(),   local_size, MPI_DOUBLE, 
                phi_master.data(), sizes.data(), displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    // std::ofstream file("poission_4/phi_" + std::to_string(rank) + ".dat");
    double end_time = MPI_Wtime();
    if (rank == 0){std::cout << (end_time - start_time) * 1000.0 << std::endl;}

    // saving
    if (rank == 0){
        std::ofstream file("poission_parallel_p_" + std::to_string(rank) + ".dat");
        int total_Nx = phi_master.size() / Ny;

        for (int i = 0; i < total_Nx; i++){
            for (int j = 0; j < Ny; j++){
                file << phi_master[i*Ny + j] << " ";
            }
            file << "\n";
        }
        file.close();
    }
    

    MPI_Finalize();


    return 0;
}