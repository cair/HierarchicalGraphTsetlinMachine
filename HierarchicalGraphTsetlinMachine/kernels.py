# Copyright (c) 2026 Ole-Christoffer Granmo and the University of Agder

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

code_header = """
    #include <curand_kernel.h>
    
    #define THRESHOLD_LOCAL 4

    #define INT_SIZE 32

    #if (LITERALS % 32 != 0)
    #define FILTER (~(0xffffffff << (LITERALS % INT_SIZE)))
    #else
    #define FILTER 0xffffffff
    #endif

    #if (MESSAGE_LITERALS % 32 != 0)
    #define MESSAGE_FILTER (~(0xffffffff << (MESSAGE_LITERALS % INT_SIZE)))
    #else
    #define MESSAGE_FILTER 0xffffffff
    #endif

    #if OR_ALTERNATIVES < 1 || OR_ALTERNATIVES > 32
        #error "OR_ALTERNATIVES must be between 1 and 32: the per-node alternative mask is a 32-bit unsigned int"
    #endif

    __device__ inline unsigned int *ta_block(unsigned int *ta, int clause, int or_alt, int chunks)
    {
        return &ta[(clause*OR_ALTERNATIVES + or_alt)*chunks*STATE_BITS];
    }

    __device__ inline int calculate_target(int y, int class_sum) {
        if (y == THRESHOLD) {
            return 1;
        } else if (y == -THRESHOLD) {
            return -1;
        } else {
            return 1 - 2*(class_sum > y);
        }
    }

    __device__ inline int clip_class_sum(int class_sum) {
        if (class_sum > THRESHOLD) {
            return THRESHOLD;
        } else if (class_sum < -THRESHOLD) {
            return -THRESHOLD;
        } else {
            return class_sum;
        }
    }
"""

code_update = """
    extern "C"
    {
        // Counts number of include actions for a given clause
        __device__ inline int count_number_of_include_actions_message(unsigned int *ta_state)
        {
            int number_of_include_actions = 0;
            for (int k = 0; k < MESSAGE_CHUNKS-1; ++k) {
                unsigned int ta_pos = k*STATE_BITS + STATE_BITS-1;
                number_of_include_actions += __popc(ta_state[ta_pos]);
            }
            unsigned int ta_pos = (MESSAGE_CHUNKS-1)*STATE_BITS + STATE_BITS-1;
            number_of_include_actions += __popc(ta_state[ta_pos] & MESSAGE_FILTER);

            return(number_of_include_actions);
        }


        // Counts number of include actions for a given clause
        __device__ inline int count_number_of_include_actions(unsigned int *ta_state)
        {
            int number_of_include_actions = 0;
            for (int k = 0; k < TA_CHUNKS-1; ++k) {
                unsigned int ta_pos = k*STATE_BITS + STATE_BITS-1;
                number_of_include_actions += __popc(ta_state[ta_pos]);
            }
            unsigned int ta_pos = (TA_CHUNKS-1)*STATE_BITS + STATE_BITS-1;
            number_of_include_actions += __popc(ta_state[ta_pos] & FILTER);

            return(number_of_include_actions);
        }

        // Increment the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
        __device__ inline void inc(unsigned int *ta_state, int chunk, unsigned int active)
        {
            unsigned int carry, carry_next;
            int id = chunk*STATE_BITS;
            carry = active;
            for (int b = 0; b < STATE_BITS; ++b) {
                if (carry == 0)
                    break;

                carry_next = ta_state[id + b] & carry; // Sets carry bits (overflow) passing on to next bit
                ta_state[id + b] = ta_state[id + b] ^ carry; // Performs increments with XOR
                carry = carry_next;
            }

            if (carry > 0) {
                for (int b = 0; b < STATE_BITS; ++b) {
                    ta_state[id + b] |= carry;
                }
            }   
        }

        // Decrement the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
        __device__ inline void dec(unsigned int *ta_state, int chunk, unsigned int active)
        {
            unsigned int carry, carry_next;
            int id = chunk*STATE_BITS;
            carry = active;
            for (int b = 0; b < STATE_BITS; ++b) {
                if (carry == 0)
                    break;
                    
                carry_next = (~ta_state[id + b]) & carry; // Sets carry bits (overflow) passing on to next bit
                ta_state[id + b] = ta_state[id + b] ^ carry; // Performs increments with XOR
                carry = carry_next;
            }

            if (carry > 0) {
                for (int b = 0; b < STATE_BITS; ++b) {
                    ta_state[id + b] &= ~carry;
                }
            } 
        }

        __device__ inline void update_clause_message(
            curandState *localState,
            float s,
            int target_sign,
            unsigned int *ta_state,
            int clause_output,
            int clause_node,
            int *X
        )
        {
            if (target_sign > 0) {
                int number_of_include_actions = count_number_of_include_actions_message(ta_state);

                // Type I Feedback
                for (int ta_chunk = 0; ta_chunk < MESSAGE_CHUNKS; ++ta_chunk) {
                    // Generate random bit values
                    unsigned int la_feedback = 0;
                    for (int b = 0; b < INT_SIZE; ++b) {
                        if (curand_uniform(localState) <= 1.0/s) {
                            la_feedback |= (1 << b);
                        }
                    }

                    if (clause_output && number_of_include_actions <= LITERAL_BUDGET) {
                        #if BOOST_TRUE_POSITIVE_FEEDBACK == 1
                            inc(ta_state, ta_chunk, X[clause_node*MESSAGE_CHUNKS + ta_chunk]);
                        #else
                            inc(ta_state, ta_chunk, X[clause_node*MESSAGE_CHUNKS + ta_chunk] & (~la_feedback));
                        #endif

                        dec(ta_state, ta_chunk, (~X[clause_node*MESSAGE_CHUNKS + ta_chunk]) & la_feedback);
                    } else {
                        dec(ta_state, ta_chunk, la_feedback);
                    }
                }
            } else if (target_sign < 0 && clause_output) {
                // Type II Feedback

                for (int ta_chunk = 0; ta_chunk < MESSAGE_CHUNKS; ++ta_chunk) {
                    inc(ta_state, ta_chunk, (~X[clause_node*MESSAGE_CHUNKS + ta_chunk]) & (~ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1]));
                }
            }
        }

        __device__ inline void update_clause(
            curandState *localState,
            float s,
            int target_sign,
            unsigned int *ta_state,
            int clause_output,
            int clause_node,
            int *X
        )
        {
            if (target_sign > 0) {
                // Type I Feedback

                int number_of_include_actions = count_number_of_include_actions(ta_state);

                for (int ta_chunk = 0; ta_chunk < TA_CHUNKS; ++ta_chunk) {
                    // Generate random bit values
                    unsigned int la_feedback = 0;
                    for (int b = 0; b < INT_SIZE; ++b) {
                        if (curand_uniform(localState) <= 1.0/s) {
                            la_feedback |= (1 << b);
                        }
                    }

                    if (clause_output && number_of_include_actions <= LITERAL_BUDGET) {
                        #if BOOST_TRUE_POSITIVE_FEEDBACK == 1
                            inc(ta_state, ta_chunk, X[clause_node*TA_CHUNKS + ta_chunk]);
                        #else
                            inc(ta_state, ta_chunk, X[clause_node*TA_CHUNKS + ta_chunk] & (~la_feedback));
                        #endif

                        dec(ta_state, ta_chunk, (~X[clause_node*TA_CHUNKS + ta_chunk]) & la_feedback);
                    } else {
                        dec(ta_state, ta_chunk, la_feedback);
                    }
                }
            } else if (target_sign < 0 && clause_output) {
                // Type II Feedback

                for (int ta_chunk = 0; ta_chunk < TA_CHUNKS; ++ta_chunk) {
                    inc(ta_state, ta_chunk, (~X[clause_node*TA_CHUNKS + ta_chunk]) & (~ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1]));
                }
            }
        }

       __global__ void update_message(
            curandState *state,
            float s,
            unsigned int *global_ta_state,
            int *clause_weights,
            unsigned int *global_clause_node_output,
            int *class_sum,
            int *y,
            int example,
            int number_of_nodes,
            int *clause_node,
            int *X
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            curandState localState = state[index];

            int target[CLASSES];
            float absolute_prediction_error[CLASSES];

            for (int class_id = 0; class_id < CLASSES; ++class_id) {
                int clipped_class_sum = clip_class_sum(class_sum[class_id]);
                target[class_id] = calculate_target(y[example*CLASSES + class_id], clipped_class_sum);
                absolute_prediction_error[class_id] = abs(y[example*CLASSES + class_id] - clipped_class_sum);
            }

            for (int clause_or_alternative = index; clause_or_alternative < CLAUSES*OR_ALTERNATIVES; clause_or_alternative += stride) {
                int clause = clause_or_alternative / OR_ALTERNATIVES;
                int or_alternative = clause_or_alternative % OR_ALTERNATIVES;

                int true_or_alternatives = 0;
                if (clause_node[clause] != -1) {
                    true_or_alternatives = __popc(global_clause_node_output[clause*number_of_nodes + clause_node[clause]]);
                }

                int firing_on_the_same_node = 1;
                if (clause_node[clause] != -1) {
                    for (int other_clause = 0; other_clause < CLAUSES; ++other_clause) {
                        if (clause != other_clause && clause_node[clause] == clause_node[other_clause]) {
                            ++firing_on_the_same_node;
                        }
                    }
                }

                unsigned int *ta_state = &global_ta_state[clause*OR_ALTERNATIVES*MESSAGE_CHUNKS*STATE_BITS + or_alternative*MESSAGE_CHUNKS*STATE_BITS];

                for (int class_id = 0; class_id < CLASSES; ++class_id) {
                    int sign = (clause_weights[class_id*CLAUSES + clause] >= 0) - (clause_weights[class_id*CLAUSES + clause] < 0);
                    
                    int feedback = target[class_id]*sign;   // +1 Type I, -1 Type II
                    
                    float local_update_p = 1.0;
                    
                    if (clause_node[clause] != -1) {
                        local_update_p *= 1.0 / true_or_alternatives;
                    }

                    //if (feedback > 0 && (clause_node[clause] != -1) && (global_clause_node_output[clause*number_of_nodes + clause_node[clause]] & (1u << or_alternative))) {
                    //    local_update_p *= 1.0 / true_or_alternatives;
                    //} else if (feedback < 0) {
                    //    local_update_p *= 1.0 / true_or_alternatives;
                    //}

                    if ((target[class_id] == 1 || curand_uniform(&localState) <= 1.0*Q/max(1, CLASSES-1))
                        && (curand_uniform(&localState) <= (1.0/firing_on_the_same_node)*absolute_prediction_error[class_id]/(2*THRESHOLD))
                        && (curand_uniform(&localState) <= local_update_p)
                    ) {
                        update_clause_message(
                            &localState,
                            s,
                            target[class_id]*sign,
                            ta_state,
                            (clause_node[clause] != -1) && (global_clause_node_output[clause*number_of_nodes + clause_node[clause]] & (1u << or_alternative)),
                            clause_node[clause],
                            X
                        );
                    }
                }
            }
        
            state[index] = localState;
        }

        __global__ void update(
            curandState *state,
            float s,
            unsigned int *global_ta_state,
            int *clause_weights,
            unsigned int *global_clause_node_output,
            int *class_sum,
            int *y,
            int example,
            int number_of_nodes,
            int graph_index,
            int *clause_node,
            int *X
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            curandState localState = state[index];

            int target[CLASSES];
            float absolute_prediction_error[CLASSES];

            for (int class_id = 0; class_id < CLASSES; ++class_id) {
                int clipped_class_sum = clip_class_sum(class_sum[class_id]);
                target[class_id] = calculate_target(y[example*CLASSES + class_id], clipped_class_sum);
                absolute_prediction_error[class_id] = abs(y[example*CLASSES + class_id] - clipped_class_sum);
            }

            X = &X[graph_index * TA_CHUNKS];

            for (int clause_or_alternative = index; clause_or_alternative < CLAUSES*OR_ALTERNATIVES; clause_or_alternative += stride) {
                int clause = clause_or_alternative / OR_ALTERNATIVES;
                int or_alternative = clause_or_alternative % OR_ALTERNATIVES;

                int true_or_alternatives = 0;
                if (clause_node[clause] != -1) {
                    true_or_alternatives = __popc(global_clause_node_output[clause*number_of_nodes + clause_node[clause]]);
                }
                
                int firing_on_the_same_node = 1;
                if (clause_node[clause] != -1) {
                    for (int other_clause = 0; other_clause < CLAUSES; ++other_clause) {
                        if (clause != other_clause && clause_node[clause] == clause_node[other_clause]) {
                            ++firing_on_the_same_node;
                        }
                    }
                }

                unsigned int *ta_state = &global_ta_state[clause*OR_ALTERNATIVES*TA_CHUNKS*STATE_BITS + or_alternative*TA_CHUNKS*STATE_BITS];

                for (int class_id = 0; class_id < CLASSES; ++class_id) {
                    int sign = (clause_weights[class_id*CLAUSES + clause] >= 0) - (clause_weights[class_id*CLAUSES + clause] < 0);
                    
                    int feedback = target[class_id]*sign; // +1 Type I, -1 Type II
                 
                    float local_update_p = 1.0;

                    if (clause_node[clause] != -1) {
                        local_update_p *= 1.0 / true_or_alternatives;
                    }
                    
//                    if (feedback > 0 && (clause_node[clause] != -1) && (global_clause_node_output[clause*number_of_nodes + clause_node[clause]] & (1u << or_alternative))) {
//                        local_update_p *= 1.0 / true_or_alternatives;
//                    } else if (feedback < 0) {
//                        local_update_p *= 1.0 / true_or_alternatives;
//                    }

                    if ((target[class_id] == 1 || curand_uniform(&localState) <= 1.0*Q/max(1, CLASSES-1))
                        && (curand_uniform(&localState) <= (1.0/firing_on_the_same_node)*absolute_prediction_error[class_id]/(2*THRESHOLD))
                        && (curand_uniform(&localState) <= local_update_p)
                    ) {
                        update_clause(
                            &localState,
                            s,
                            target[class_id]*sign,
                            ta_state,
                            (clause_node[clause] != -1) && (global_clause_node_output[clause*number_of_nodes + clause_node[clause]] & (1u << or_alternative)),
                            clause_node[clause],
                            X
                        );
                    }
                }
            }
            
            state[index] = localState;
        }
    }
"""

code_evaluate = """
    extern "C"
    {
        __global__ void evaluate(
            unsigned int *global_clause_node_output,
            int *clause_weights,
            int number_of_nodes,
            int *class_sum,
            int clause_output_stride
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            for (int clause = index; clause < CLAUSES; clause += stride) {
                unsigned int clause_output = 0;
                for (int k = 0; k < number_of_nodes; ++k) {
                    if (global_clause_node_output[clause_output_stride*(DEPTH-1) + clause*number_of_nodes + k] != 0) {
                        int clause_node_output = 1;
                        for (int d = 0; d < DEPTH; ++d) {
                            clause_node_output *= __popc(global_clause_node_output[clause_output_stride*d + clause*number_of_nodes + k]);
                            //clause_node_output *= global_clause_node_output[clause_output_stride*d + clause*number_of_nodes + k] != 0;
                        }
                    
                        if (clause_node_output > clause_output) {
                            clause_output = clause_node_output;
                        }
                    }
                }

                if (clause_output > 0) {
                    for (int class_id = 0; class_id < CLASSES; ++class_id) {
                        int clause_weight = clause_weights[class_id*CLAUSES + clause];
                        atomicAdd(&class_sum[class_id], clause_weight*clause_output);                 
                    }
                }
            }
        }

        __global__ void select_clause_node(
            curandState *state,
            unsigned int *global_clause_node_output,
            int number_of_nodes,
            int *clause_node
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            curandState localState = state[index];

            for (int clause = index; clause < CLAUSES; clause += stride) {
                unsigned int *clause_node_output = &global_clause_node_output[clause*number_of_nodes];
    
                int number_of_clause_true_nodes = 0;
                for (int node = 0; node < number_of_nodes; ++node) {
                    if (clause_node_output[node] != 0) {
                        number_of_clause_true_nodes++;
                    }
                }

                if (number_of_clause_true_nodes > 0) {
                    int selected_clause_true_node = curand(&localState) % number_of_clause_true_nodes;
                    for (int node = 0; node < number_of_nodes; ++node) {
                        if (clause_node_output[node] != 0) {
                            if (selected_clause_true_node == 0) {
                                clause_node[clause] = node;
                                break;
                            }
                            
                            selected_clause_true_node--;
                        }
                    }
                } else {
                    clause_node[clause] = -1;
                }
            }

            state[index] = localState;
        }

        __global__ void update_weights(
            curandState *state,
            int *clause_weights,
            int *class_sum,
            int *y,
            int example,
            int *clause_node
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            curandState localState = state[index];

            for (int clause = index; clause < CLAUSES; clause += stride) {
                for (int class_id = 0; class_id < CLASSES; ++class_id) {
                    int clipped_class_sum = clip_class_sum(class_sum[class_id]);
                    int target = calculate_target(y[example*CLASSES + class_id], clipped_class_sum);

                    int sign = (clause_weights[class_id*CLAUSES + clause] >= 0) - (clause_weights[class_id*CLAUSES + clause] < 0);
                    int absolute_prediction_error = abs(y[example*CLASSES + class_id] - clipped_class_sum);

                    if (
                        clause_node[clause] != -1
                        && (target == 1 || curand_uniform(&localState) <= 1.0*Q/max(1, CLASSES-1))
                        && (curand_uniform(&localState) <= 1.0*absolute_prediction_error/(2*THRESHOLD))
                    ) {
                        if (target*sign > 0 && abs(clause_weights[class_id*CLAUSES + clause]) < INT_MAX) {
                            clause_weights[class_id*CLAUSES + clause] += sign;
                        } else if (target*sign < 0) {
                            clause_weights[class_id*CLAUSES + clause] -= sign;

                            #if NEGATIVE_CLAUSES == 0
                                if (clause_weights[class_id*CLAUSES + clause] < 1) {
                                    clause_weights[class_id*CLAUSES + clause] = 1;
                                }
                            #endif
                        }
                    }
                }
            }

            state[index] = localState;
        }

        __global__ void calculate_messages(
            unsigned int *global_ta_state,
            int *node_type,
            int number_of_node_types,
            int number_of_nodes,
            int graph_index,
            unsigned int *global_clause_node_output,
            unsigned int *global_X
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            unsigned int *X = &global_X[graph_index * TA_CHUNKS];

            for (int clause_node = index; clause_node < CLAUSES*number_of_nodes; clause_node += stride) {
                int clause = clause_node % CLAUSES;
                int node = clause_node / CLAUSES;

                unsigned int or_alternative_output_mask = 0;
                if (node_type[graph_index + node] == (clause % number_of_node_types)) {
                    for (int or_alternative = 0; or_alternative < OR_ALTERNATIVES; ++or_alternative) {
                        unsigned int *ta_state = ta_block(global_ta_state, clause, or_alternative, TA_CHUNKS);

                        unsigned int clause_node_output = 1;      
                        for (int ta_chunk = 0; ta_chunk < TA_CHUNKS-1; ++ta_chunk) {
                            if ((ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1] & X[node*TA_CHUNKS + ta_chunk]) != ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1]) {
                                clause_node_output = 0;
                                break;
                            }
                        }

                        if ((ta_state[(TA_CHUNKS-1)*STATE_BITS + STATE_BITS - 1] & X[node*TA_CHUNKS + TA_CHUNKS-1] & FILTER) != (ta_state[(TA_CHUNKS-1)*STATE_BITS + STATE_BITS - 1] & FILTER)) {
                            clause_node_output = 0;
                        }

                        if (clause_node_output) {
                            or_alternative_output_mask |= (1u << or_alternative);
                        }
                    }
                }

                global_clause_node_output[clause*number_of_nodes + node] = or_alternative_output_mask;
            }
        }

        __global__ void calculate_messages_conditional(
            unsigned int *global_ta_state,
            int *node_type,
            int number_of_node_types,
            int number_of_nodes,
            int graph_index,
            unsigned int *global_clause_node_output_condition,
            unsigned int *global_clause_node_output,
            unsigned int *X
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            for (int clause_node = index; clause_node < CLAUSES*number_of_nodes; clause_node += stride) {
                int clause = clause_node % CLAUSES;
                int node = clause_node / CLAUSES;
        
                unsigned int previous_or_alternative_output_mask = global_clause_node_output_condition[clause*number_of_nodes + node];

                unsigned int or_alternative_output_mask = 0;
                if (previous_or_alternative_output_mask != 0 && node_type[graph_index + node] == (clause % number_of_node_types)) {
                    for (int or_alternative = 0; or_alternative < OR_ALTERNATIVES; ++or_alternative) {
                        unsigned int *ta_state = ta_block(global_ta_state, clause, or_alternative, MESSAGE_CHUNKS);

                        unsigned int clause_node_output = 1;
                        for (int ta_chunk = 0; ta_chunk < MESSAGE_CHUNKS-1; ++ta_chunk) {
                            if ((ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1] & X[node*MESSAGE_CHUNKS + ta_chunk]) != ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1]) {
                                clause_node_output = 0;
                                break;
                            }
                        }

                        if ((ta_state[(MESSAGE_CHUNKS-1)*STATE_BITS + STATE_BITS - 1] & X[node*MESSAGE_CHUNKS + MESSAGE_CHUNKS-1] & MESSAGE_FILTER) != (ta_state[(MESSAGE_CHUNKS-1)*STATE_BITS + STATE_BITS - 1] & MESSAGE_FILTER)) {
                            clause_node_output = 0;
                        }

                        if (clause_node_output) {
                           or_alternative_output_mask |= (1u << or_alternative);
                        }
                    }
                }

                global_clause_node_output[clause*number_of_nodes + node] = or_alternative_output_mask;
            }
        }

        __global__ void prepare_messages(
            int number_of_nodes,
            unsigned int *clause_X_int
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            for (int node_message_bit = index; node_message_bit < number_of_nodes * MESSAGE_FEATURES; node_message_bit += stride) {
                int node = node_message_bit / MESSAGE_FEATURES;
                int message_bit = node_message_bit % MESSAGE_FEATURES;

                clause_X_int[node * MESSAGE_LITERALS + message_bit] = 0;
                clause_X_int[node * MESSAGE_LITERALS + MESSAGE_FEATURES + message_bit] = 1;

                //if (message_bit >= EDGE_TYPES) {
                //   clause_X_int[node * MESSAGE_LITERALS + message_bit] = 0;
                //} else {
                //    clause_X_int[node * MESSAGE_LITERALS + message_bit] = 1;
                //}
            }
        }

        __global__ void exchange_messages(
            int number_of_nodes,
            int *hypervectors,
            unsigned int *global_clause_node_output,
            int node_index,
            int global_edge_index,
            int *number_of_graph_node_edges,
            int *edge,
            unsigned int *clause_X_int
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            int bit[MESSAGE_BITS];

            for (int clause = index; clause < CLAUSES; clause += stride) {
                for (int bit_index = 0; bit_index < MESSAGE_BITS; ++bit_index) {
                     bit[bit_index] = hypervectors[clause*MESSAGE_BITS + bit_index];
                }

                int edge_index = global_edge_index;
                for (int source_node = 0; source_node < number_of_nodes; ++source_node) {
                    if (global_clause_node_output[clause*number_of_nodes + source_node] != 0) { 
                        for (int i = 0; i < number_of_graph_node_edges[node_index + source_node]; ++i) {
                            int destination_node = edge[(edge_index + i) * 2];
                            int edge_type = edge[(edge_index + i)* 2 + 1];

                            for (int bit_index = 0; bit_index < MESSAGE_BITS; ++bit_index) {
                                int shifted_bit = (bit[bit_index] + edge_type) % MESSAGE_SIZE;
                                clause_X_int[EDGE_TYPES + destination_node * MESSAGE_LITERALS + shifted_bit] = 1;
                                //clause_X_int[EDGE_TYPES + destination_node * MESSAGE_LITERALS + MESSAGE_FEATURES + shifted_bit] = 0;

                                //clause_X_int[destination_node * MESSAGE_LITERALS + edge_type] = 1;
                                clause_X_int[destination_node * MESSAGE_LITERALS + MESSAGE_FEATURES + edge_type] = 0;
                                
                                //clause_X_int[EDGE_TYPES + destination_node * MESSAGE_LITERALS + shifted_bit] = 1;
                                //clause_X_int[destination_node * MESSAGE_LITERALS + edge_type] = 0;
                            }
                        }
                    }
                    edge_index += number_of_graph_node_edges[node_index + source_node];
                }
            }
        }

        __global__ void encode_messages(
            int number_of_nodes,
            unsigned int *clause_X_int,
            unsigned int *clause_X
        )
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            for (int node_message_chunk = index; node_message_chunk < number_of_nodes * MESSAGE_CHUNKS; node_message_chunk += stride) {
                int node = node_message_chunk / MESSAGE_CHUNKS;
                int message_chunk = node_message_chunk % MESSAGE_CHUNKS;
                int X_int_base = node*MESSAGE_LITERALS + message_chunk * INT_SIZE;

                int message = 0;
                for (int bit_pos = 0; (bit_pos < INT_SIZE) && (message_chunk * INT_SIZE + bit_pos < MESSAGE_LITERALS); ++bit_pos) {
                    if (clause_X_int[X_int_base + bit_pos]) {
                        message |= (1 << bit_pos);
                    }
                }

                clause_X[node*MESSAGE_CHUNKS + message_chunk] = message;
            }
        }
    }
"""

code_prepare = """
    extern "C"
    {
        __global__ void prepare_message_ta_state(unsigned int *global_ta_state)
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            for (unsigned long long clause = index; clause < CLAUSES; clause += stride) {
                for (int or_alternative = 0; or_alternative < OR_ALTERNATIVES; ++or_alternative) {
                    unsigned int *ta_state = ta_block(global_ta_state, clause, or_alternative, MESSAGE_CHUNKS);
                    for (int message_ta_chunk = 0; message_ta_chunk < MESSAGE_CHUNKS; ++message_ta_chunk) {
                        for (int b = 0; b < STATE_BITS-1; ++b) {
                            ta_state[message_ta_chunk*STATE_BITS + b] = ~0;
                        }
                        ta_state[message_ta_chunk*STATE_BITS + STATE_BITS - 1] = 0;
                    }
                }
            }
        }

        __global__ void prepare(curandState *state, unsigned int *global_ta_state, int *clause_weights, int *class_sum)
        {
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            int stride = blockDim.x * gridDim.x;

            curandState localState = state[index];

            for (unsigned long long clause = index; clause < CLAUSES; clause += stride) {
                for (unsigned long long class_id = 0; class_id < CLASSES; ++class_id) {
                    #if NEGATIVE_CLAUSES == 1
                        clause_weights[class_id*CLAUSES + clause] = 1 - 2 * (curand(&localState) % 2); // 1 - 2*(clause % CLASSES != class_id);
                    #else
                        clause_weights[class_id*CLAUSES + clause] = 1;
                    #endif
                }

                for (int or_alternative = 0; or_alternative < OR_ALTERNATIVES; ++or_alternative) {
                    unsigned int *ta_state = ta_block(global_ta_state, clause, or_alternative, TA_CHUNKS);
                    for (int ta_chunk = 0; ta_chunk < TA_CHUNKS; ++ta_chunk) {
                        for (int b = 0; b < STATE_BITS-1; ++b) {
                            ta_state[ta_chunk*STATE_BITS + b] = ~0;
                        }
                        ta_state[ta_chunk*STATE_BITS + STATE_BITS - 1] = 0;
                    }
                }
            }

            state[index] = localState;
        }
    }
"""

code_transform = """
	extern "C" {

	__global__ void transform(
        unsigned int *global_clause_node_output,
        int number_of_nodes,
        int *transformed_X
    )
    {
		int index = blockIdx.x * blockDim.x + threadIdx.x;
		int stride = blockDim.x * gridDim.x;

		for (int clause = index; clause < CLAUSES; clause += stride) {
			int clause_output = 0;
			for (int node = 0; node < number_of_nodes; node++) {
				if (global_clause_node_output[clause * number_of_nodes + node] != 0) {
					clause_output = 1;
					break;
				}
			}

			if (clause_output)
				transformed_X[clause] = 1;
			else
				transformed_X[clause] = 0;
		}
	}

	__global__ void transform_nodewise(
        unsigned int *global_clause_node_output,
        int number_of_nodes,
        int *transformed_X
    )
    {
		int index = blockIdx.x * blockDim.x + threadIdx.x;
		int stride = blockDim.x * gridDim.x;

		for (int clause = index; clause < CLAUSES; clause += stride) {
			for (int node = 0; node < number_of_nodes; node++) {
				transformed_X[clause * number_of_nodes + node] = global_clause_node_output[clause * number_of_nodes+ node] != 0;
			}
		}
	}

	}

"""

code_clauses = """
extern "C" {

__global__ void get_ta_states(unsigned int *ta_state, unsigned int chunks, unsigned int literals, unsigned int *out) {
    // :param: global_ta_state
    // Array of TAs for each literal.
    //
    // :param: chunks
    // Number of chunks.
    //
    // :param: literals
    // Number of literals.
    //
    // Shape:
    // For Clauses:
    //        (         CLAUSES,        TA_CHUNKS,           STATE_BITS)
    //        (number of clauses, number of chunks, number of state bits)
    // For Messages:
    //        (         CLAUSES,            MESSAGE_CHUNKS,           STATE_BITS)
    //        (number of clauses, number of message chunks, number of state bits)
    //
    //
    // :param: out
    // Output array to store the state values of each TA.
    // Shape: (CLAUSES, literals)
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int clause = index; clause < CLAUSES; clause += stride) {
        unsigned int *local_ta_state = &ta_state[clause * chunks * STATE_BITS];

        for (int literal = 0; literal < literals; ++literal) {
            unsigned int state = 0;
            int chunk_nr = literal / INT_SIZE;
            int chunk_pos = literal % INT_SIZE;

            for (int bit = 0; bit < STATE_BITS; ++bit)
                if (local_ta_state[chunk_nr * STATE_BITS + bit] & (1 << chunk_pos)) state |= (1 << bit);

            out[clause * literals + literal] = state;
        }
    }

}


__global__ void get_hyperliterals(unsigned int *ta_state, unsigned int chunks, unsigned int literals, unsigned int *out) {
    // :param: global_ta_state
    // Array of TAs for each literal.
    //
    // :param: chunks
    // Number of chunks.
    //
    // :param: literals
    // Number of literals.
    //
    // Shape:
    // For Clauses:
    //        (         CLAUSES,        TA_CHUNKS,           STATE_BITS)
    //        (number of clauses, number of chunks, number of state bits)
    // For Messages:
    //        (         CLAUSES,            MESSAGE_CHUNKS,           STATE_BITS)
    //        (number of clauses, number of message chunks, number of state bits)
    //
    //
    // :param: out
    // Output array to store the include/exclude action of each TA.
    // Shape: (CLAUSES, literals)
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int clause = index; clause < CLAUSES; clause += stride) {
        unsigned int *local_ta_state = &ta_state[clause * chunks * STATE_BITS];

        for (int literal = 0; literal < literals; ++literal) {
            int chunk_nr = literal / INT_SIZE;
            int chunk_pos = literal % INT_SIZE;
            out[clause * literals + literal] = (local_ta_state[chunk_nr * STATE_BITS + STATE_BITS - 1] & (1 << chunk_pos)) > 0;
        }
    }

}

}

"""
